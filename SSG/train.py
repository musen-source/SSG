import os
import time
import numpy as np
import torch
import logging
from transformers import BertTokenizer
import tensorboard_logger as tb_logger
import arguments

from lib import evaluation
from lib import image_caption
from lib.vse import VSEModel
from lib.evaluation import i2t, t2i, AverageMeter, LogCollector, encode_data, compute_sim
from graph_lib import extra_parameters


def _linear_warmup(epoch, start, end, v0, v1):
    if epoch <= start:
        return v0
    if epoch >= end:
        return v1
    t = (epoch - start) / float(end - start)
    return v0 + t * (v1 - v0)


def main():
    parser = arguments.get_argument_parser()
    parser = extra_parameters(parser)
    opt = parser.parse_args()

    opt.model_name = opt.logger_name

    if not opt.multi_gpu:
        torch.cuda.set_device(opt.gpu_id)

    if not os.path.exists(opt.model_name):
        os.makedirs(opt.model_name)

    logging.basicConfig(
        filename=os.path.join(opt.logger_name, 'train.txt'),
        filemode='w',
        format='%(asctime)s %(message)s',
        level=logging.INFO
    )
    logger = logging.getLogger(__name__)
    logger.info(opt)

    tb_logger.configure(opt.logger_name, flush_secs=5)
    arguments.save_parameters(opt, opt.logger_name)

    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    train_loader = image_caption.get_train_loader(opt.data_path, tokenizer, opt.batch_size, opt.workers, opt)
    split = 'testall' if opt.dataset == 'coco' else 'test'
    test_loader = image_caption.get_test_loader(opt.data_path, split, tokenizer, opt.batch_size, opt.workers, opt)

    logger.info('Number of images for train-set: {}'.format(train_loader.dataset.num_images))

    model = VSEModel(opt)
    start_epoch = 0

    if (not model.is_data_parallel) and opt.multi_gpu:
        model.make_data_parallel()

    best_rsum = 0

    for epoch in range(start_epoch, opt.num_epochs):
        if epoch == 0:
            logger.info('Log saving path: ' + opt.logger_name)
            logger.info('Models saving path: ' + opt.model_name)

        adjust_learning_rate(opt, model.optimizer, epoch)

        # ---- Alignment schedule warmup (recommended for stability) ----
        align_w_max = float(getattr(opt, "align_loss_weight", 0.1))
        align_topk_max = int(getattr(opt, "align_topk", 8))

        # ramp during first 5 epochs
        opt.align_loss_weight = _linear_warmup(epoch, 0, 5, 0.0, align_w_max)
        opt.align_topk = int(_linear_warmup(epoch, 0, 5, 2, align_topk_max))

        if hasattr(model, "set_epoch_hyperparams"):
            model.set_epoch_hyperparams(epoch=epoch, align_topk=opt.align_topk, align_loss_weight=opt.align_loss_weight)
        # --------------------------------------------------------------

        if (epoch >= opt.vse_mean_warmup_epochs):
            opt.max_violation = True
            model.set_max_violation(opt.max_violation)

        train(opt, train_loader, model, epoch)
        rsum = validate(opt, test_loader, model)

        is_best = rsum > best_rsum
        best_rsum = max(rsum, best_rsum)

        logger.info("Epoch: [{}], Best rsum: {:.1f}".format(epoch, best_rsum))

        state = {
            'model': model.state_dict(),
            'opt': opt,
            'epoch': epoch + 1,
            'best_rsum': best_rsum,
            'Eiters': model.Eiters
        }
        save_checkpoint(state, is_best, prefix=opt.model_name)

    logger.info('Train finish.')

    # evaluation after training
    logger.info('Evaluate the model')

    base = opt.logger_name
    logging.basicConfig(
        filename=os.path.join(base, 'eval.txt'),
        filemode='w',
        format='%(asctime)s %(message)s',
        level=logging.INFO,
        force=True
    )
    logger = logging.getLogger()

    logger.info('Evaluating {}'.format(base))
    model_path = os.path.join(base, 'model_best.pth')
    save_path = os.path.join(base, 'results_{}.npy'.format(opt.dataset)) if opt.save_results else None

    if opt.dataset == 'coco':
        evaluation.evalrank(model_path, opt=opt, tokenizer=tokenizer, model=model, split='testall', fold5=True, save_path=save_path)
    else:
        evaluation.evalrank(model_path, opt=opt, tokenizer=tokenizer, model=model, split='test', fold5=False, save_path=save_path)

    logger.info('Evaluation finish')


def train(opt, train_loader, model, epoch):
    logger = logging.getLogger(__name__)
    batch_time = AverageMeter()
    data_time = AverageMeter()
    train_logger = LogCollector()

    if epoch == 0:
        logger.info('image encoder trainable parameters: {}M'.format(count_params(model.img_enc)))
        logger.info('txt encoder trainable parameters: {}M'.format(count_params(model.txt_enc)))
        logger.info('criterion trainable parameters: {}M'.format(count_params(model.criterion)))

    end = time.time()
    n_batch = len(train_loader.dataset) // opt.batch_size

    model.train_start()

    for i, train_data in enumerate(train_loader):
        data_time.update(time.time() - end)
        model.logger = train_logger

        images, img_lengths, captions, lengths, ids, img_ids, repeat = train_data

        model.train_emb(
            images, captions, lengths,
            image_lengths=img_lengths,
            img_ids=img_ids,
            epoch=epoch,
            repeat=repeat
        )

        batch_time.update(time.time() - end)
        end = time.time()

        if model.Eiters % opt.log_step == 0:
            logging.info(
                'Epoch: [{0}][{1}/{2}]\t'
                '{e_log}\t'
                'Batch-Time {batch_time.val:.2f} ({batch_time.avg:.2f})\t'
                .format(epoch, i + 1, n_batch, batch_time=batch_time,
                        data_time=data_time, e_log=str(model.logger))
            )

        tb_logger.log_value('epoch', epoch, step=model.Eiters)
        tb_logger.log_value('step', i, step=model.Eiters)
        tb_logger.log_value('batch_time', batch_time.val, step=model.Eiters)
        tb_logger.log_value('data_time', data_time.val, step=model.Eiters)
        model.logger.tb_log(tb_logger, step=model.Eiters)


def validate(opt, val_loader, model):
    logger = logging.getLogger(__name__)
    model.val_start()

    with torch.no_grad():
        img_embs, cap_embs = encode_data(model, val_loader, opt.log_step, logging.info)

    img_embs = img_embs[::5]
    npts = img_embs.shape[0]

    sims = compute_sim(img_embs, cap_embs)

    (r1, r5, r10, medr, meanr) = i2t(npts, sims)
    logging.info("Image to text (R@1, R@5, R@10): %.1f, %.1f, %.1f" % (r1, r5, r10))

    (r1i, r5i, r10i, medri, meanr) = t2i(npts, sims)
    logging.info("Text to image (R@1, R@5, R@10): %.1f, %.1f, %.1f" % (r1i, r5i, r10i))

    currscore = r1 + r5 + r10 + r1i + r5i + r10i
    logger.info('Current rsum is {}'.format(round(currscore, 1)))

    tb_logger.log_value('r1', r1, step=model.Eiters)
    tb_logger.log_value('r5', r5, step=model.Eiters)
    tb_logger.log_value('r10', r10, step=model.Eiters)
    tb_logger.log_value('medr', medr, step=model.Eiters)
    tb_logger.log_value('meanr', meanr, step=model.Eiters)

    tb_logger.log_value('r1i', r1i, step=model.Eiters)
    tb_logger.log_value('r5i', r5i, step=model.Eiters)
    tb_logger.log_value('r10i', r10i, step=model.Eiters)
    tb_logger.log_value('medri', medri, step=model.Eiters)
    tb_logger.log_value('meanr', meanr, step=model.Eiters)

    tb_logger.log_value('rsum', currscore, step=model.Eiters)
    return currscore


def save_checkpoint(state, is_best, filename='checkpoint.pth', prefix=''):
    logger = logging.getLogger(__name__)
    tries = 2
    while tries:
        try:
            if is_best:
                torch.save(state, os.path.join(prefix, 'model_best.pth'))
        except IOError as e:
            error = e
            tries -= 1
        else:
            break
        logger.info('model save {} failed, remaining {} trials'.format(filename, tries))
        if not tries:
            raise error


def adjust_learning_rate(opt, optimizer, epoch):
    logger = logging.getLogger(__name__)
    decay_rate = opt.decay_rate
    lr_schedules = opt.lr_schedules

    if epoch in lr_schedules:
        logger.info('Current epoch num is {}, decrease all lr by 10'.format(epoch))
        for param_group in optimizer.param_groups:
            old_lr = param_group['lr']
            new_lr = old_lr * decay_rate
            param_group['lr'] = new_lr
            logger.info('new lr: {}'.format(new_lr))


def count_params(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    return round(params / (1024 ** 2), 2)


if __name__ == '__main__':
    main()
