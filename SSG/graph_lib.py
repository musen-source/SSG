import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse

from lib.loss import loss_select
from lib.mca import AdjacencyModel


def extra_parameters(parser):
    # loss function
    parser.add_argument('--base_loss', default='trip', type=str, help='the loss function for the initial embeddings.')
    parser.add_argument('--gnn_loss', default='trip', type=str, help='the loss function for the enhanced embeddings.')

    # warmup for training
    parser.add_argument('--warmup', default=8000, type=int, help='warmup iteration for instance-level interaction network')

    # Graph modelling on fragment-level
    parser.add_argument('--residual_weight', default=0.8, type=float, help='the weight of residual operation for pooling')

    # Graph modelling on instance-level
    parser.add_argument('--num_layers_enc', default=1, type=int, help='the num_layers of Transformer encoder')
    parser.add_argument('--nhead', default=16, type=int, help='the num_head for Transformer encoder')
    parser.add_argument('--dropout', default=0.1, type=float, help='the dropout rate for Transformer encoder')
    parser.add_argument('--graph_lr_factor', default=1., type=float, help='the learning rate factor for the interaction model')

    # connection and relevance relation
    parser.add_argument('--mask_weight', default=1.0, type=float, help='use extra weight for the attention matrix')
    parser.add_argument('--threshold', default=0.5, type=float, help='give a threshold for the mask proportion, 0-1')
    parser.add_argument('--topk', default=10, type=int, help='the topk for the region-word pair selection')
    parser.add_argument('--reg_loss_weight', default=10, type=float, help='the values for the regularization loss')
    parser.add_argument('--norm_input', default=1, type=int, help='if use L2-norm embeddings as input')

    # loss function
    parser.add_argument('--cross_loss', default=1, type=int, help='if compute the loss for cross embeddings')

    # ---------------- NEW: alignment loss (explicit M) ----------------
    parser.add_argument('--align_loss_weight', default=0.10, type=float,
                        help='weight for token-region alignment InfoNCE loss')
    parser.add_argument('--align_topk', default=8, type=int,
                        help='topk tokens per region in alignment matrix')
    parser.add_argument('--align_temp', default=0.07, type=float,
                        help='temperature for alignment InfoNCE loss')
    parser.add_argument('--align_warmup', default=2000, type=int,
                        help='warmup iterations before enabling alignment loss')
    # -----------------------------------------------------------------

    # ---------------- NEW: MCA soft alignment pooling (optional) ------
    parser.add_argument('--mca_align_lambda', default=0.0, type=float,
                        help='>0 enables soft alignment pooling in AdjacencyLearning; 0 keeps original max pooling')
    # -----------------------------------------------------------------

    # ---------------- NEW: fragment-level sparse semantic graph (optional)
    parser.add_argument('--use_sparse_gat', default=0, type=int,
                        help='1 enables sparse semantic GAT in image encoder (fragment-level structure graph)')
    parser.add_argument('--sem_topk', default=10, type=int,
                        help='topk semantic neighbors per node for sparse GAT')
    # -----------------------------------------------------------------

    return parser


class AlignInfoNCELoss(nn.Module):
    """
    Token-region alignment loss based on local features:
    - Compute alignment matrix M = cos(proj_v(V_region), proj_t(T_token))
    - Use top-k token alignment per region
    - Batch negatives (img i vs cap j)
    """
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        d = opt.embed_size
        self.proj_v = nn.Linear(d, d, bias=False)
        self.proj_t = nn.Linear(d, d, bias=False)
        self.temp = getattr(opt, "align_temp", 0.07)

    @staticmethod
    def _pad_mask(max_len, lengths):
        idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return idx >= lengths.unsqueeze(1)  # True = padding

    def forward(self, img_regions, cap_words, img_len, cap_len):
        """
        img_regions: [B, Nr, D]
        cap_words:   [B, Nt, D]
        img_len/cap_len: [B]
        """
        B, Nr, D = img_regions.shape
        Nt = cap_words.shape[1]

        V = F.normalize(self.proj_v(img_regions), dim=-1)
        T = F.normalize(self.proj_t(cap_words), dim=-1)

        # M: [B,Nr,Nt]
        M = torch.matmul(V, T.transpose(1, 2))

        r_pad = self._pad_mask(Nr, img_len)
        t_pad = self._pad_mask(Nt, cap_len)
        M = M.masked_fill(r_pad.unsqueeze(-1), float("-inf"))
        M = M.masked_fill(t_pad.unsqueeze(1), float("-inf"))

        topk = int(getattr(self.opt, "align_topk", 8))
        topk = max(1, min(topk, Nt))

        # score(i,j): mean over regions of mean(topk token sim)
        scores = []
        for j in range(B):
            Tj = T[j:j + 1]  # [1,Nt,D]
            Mij = torch.matmul(V, Tj.transpose(1, 2)).squeeze(0)  # [B,Nr,Nt]

            tj_pad = t_pad[j].view(1, 1, Nt).expand(B, Nr, Nt)
            Mij = Mij.masked_fill(tj_pad, float("-inf"))

            tv, _ = Mij.topk(k=topk, dim=-1)  # [B,Nr,topk]
            sij = tv.mean(dim=-1)             # [B,Nr]
            sij = sij.masked_fill(r_pad, 0.0)
            sij = sij.sum(dim=-1) / (~r_pad).sum(dim=-1).clamp_min(1)  # [B]
            scores.append(sij)

        scores = torch.stack(scores, dim=1)  # [B,B]
        logits = scores / self.temp
        labels = torch.arange(B, device=logits.device)
        return F.cross_entropy(logits, labels)


# instance-level relation modeling
class GraphLoss(torch.nn.Module):
    def __init__(self, opt):
        super().__init__()

        self.opt = opt
        self.iter_count = 0
        self.embed_size = opt.embed_size

        # base & gnn loss
        self.base_loss = loss_select(opt, loss_type=opt.base_loss)
        self.gnn_loss = loss_select(opt, loss_type=opt.gnn_loss)

        # fusion interaction mechanism (TransformerEncoder over instances)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=opt.embed_size,
            nhead=opt.nhead,
            dim_feedforward=opt.embed_size,
            dropout=opt.dropout
        )
        self.gnn = nn.TransformerEncoder(encoder_layer, num_layers=opt.num_layers_enc)

        # cross-embedding graph construction
        self.adj_model = AdjacencyModel(
            hidden_size=opt.embed_size,
            threshold=opt.threshold,
            topk=opt.topk,
            detach=True,
            align_lambda=float(getattr(opt, "mca_align_lambda", 0.0)),
            align_temp=float(getattr(opt, "align_temp", 0.07)),
        )

        # alignment projection heads to improve graph construction stability
        self.align_v = nn.Linear(opt.embed_size, opt.embed_size, bias=False)
        self.align_t = nn.Linear(opt.embed_size, opt.embed_size, bias=False)

        # explicit alignment loss (M)
        self.align_loss = AlignInfoNCELoss(opt)

    def forward(self, img_emb, cap_emb, img_ids, repeat=None):
        # get latent features and embeddings
        img_feat, img_len, img_emb, img_emb_notnorm, img_emb_pre_pool = img_emb
        cap_feat, cap_len, cap_emb, cap_emb_notnorm, cap_emb_pre_pool = cap_emb

        bs = img_emb_notnorm.shape[0]
        assert img_emb_notnorm.shape[0] == cap_emb_notnorm.shape[0]

        # base loss on initial embeddings
        base_loss = self.base_loss(img_emb, cap_emb, img_ids)

        gnn_loss = 0.0
        reg_loss = 0.0

        if self.iter_count >= self.opt.warmup:
            # Use alignment-projected local features to build better i2t/t2i relations
            img_regions_align = self.align_v(img_emb_pre_pool)
            cap_words_align = self.align_t(cap_emb_pre_pool)

            mask_weight = self.opt.mask_weight
            batch_c, batch_r, reg_loss = self.adj_model(
                img_emb, cap_emb,
                img_regions=img_regions_align,
                cap_words=cap_words_align,
                img_len=img_len,
                cap_len=cap_len,
            )

            # connection relation
            connect_mask = torch.cat(
                (torch.cat((batch_c['i2i'], batch_c['i2t']), dim=1),
                 torch.cat((batch_c['t2i'], batch_c['t2t']), dim=1)),
                dim=0
            )

            # relevance relation
            relation_mask = torch.cat(
                (torch.cat((batch_r['i2i'], batch_r['i2t']), dim=1),
                 torch.cat((batch_r['t2i'], batch_r['t2t']), dim=1)),
                dim=0
            )

            mask = mask_weight * relation_mask.masked_fill_(~connect_mask, float('-inf'))

            # concat embeddings (2B, D)
            if self.opt.norm_input:
                all_embs = torch.cat((img_emb, cap_emb), dim=0)
            else:
                all_embs = torch.cat((img_emb_notnorm, cap_emb_notnorm), dim=0)

            # instance-level relation modeling
            all_embs_gnn = self.gnn(all_embs.unsqueeze(1), mask).squeeze(1)

            img_emb_gnn, cap_emb_gnn = torch.split(all_embs_gnn, bs, dim=0)

            img_emb_gnn = F.normalize(img_emb_gnn)
            cap_emb_gnn = F.normalize(cap_emb_gnn)

            if self.opt.cross_loss:
                gnn_loss1 = self.gnn_loss(img_emb, cap_emb_gnn, img_ids)
                gnn_loss2 = self.gnn_loss(img_emb_gnn, cap_emb, img_ids)
            else:
                gnn_loss1 = 0.0
                gnn_loss2 = 0.0

            gnn_loss3 = self.gnn_loss(img_emb_gnn, cap_emb_gnn, img_ids)
            gnn_loss = gnn_loss1 + gnn_loss2 + gnn_loss3

        loss = (base_loss + gnn_loss) + self.opt.reg_loss_weight * reg_loss

        # explicit token-region alignment InfoNCE (M)
        align_w = float(getattr(self.opt, "align_loss_weight", 0.0))
        align_warm = int(getattr(self.opt, "align_warmup", 2000))
        if align_w > 0 and self.iter_count >= align_warm:
            loss_align = self.align_loss(img_emb_pre_pool, cap_emb_pre_pool, img_len, cap_len)
            loss = loss + align_w * loss_align

        self.iter_count += 1
        return loss


if __name__ == '__main__':
    pass
