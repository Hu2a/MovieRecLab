"""Day04 BPR-MF：工程编排已提供，五个核心函数留给学习者。"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..contracts import RecallHit
from ..data.sampling import sample_negative
from .itemcf import build_positive_histories, select_seeds
from .popularity import build_seen, select_candidates


class MF(nn.Module):
    def __init__(self, num_users, num_items, dimension=64):
        super().__init__()
        if min(num_users, num_items, dimension) <= 0:
            raise ValueError("MF dimensions must be positive")
        self.user_vectors = nn.Embedding(num_users, dimension)
        self.item_vectors = nn.Embedding(num_items, dimension)
        self.item_bias = nn.Embedding(num_items, 1)
        nn.init.normal_(self.user_vectors.weight, std=.01)
        nn.init.normal_(self.item_vectors.weight, std=.01)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_idx, movie_idx):
        """练习2：同形状long索引 -> 同形状logits；不做sigmoid。

        s(u,i)=p_u·q_i+b_i。索引为局部连续索引，不是原始ID。
        保留batch=1的维度；越界沿用Embedding的IndexError。
        """
        # TODO：查用户/物品Embedding，逐元素乘后沿最后一维求和，加bias。
        # 1. 若输入为[batch]，查表后向量形状为[batch, dimension]。
        user_vectors = self.user_vectors(user_idx)
        item_vectors = self.item_vectors(movie_idx)
        
        # 2. 对最后一维求点积：[batch, dimension] -> [batch]。
        dot_product = (user_vectors * item_vectors).sum(dim=-1)
        
        # 3. bias查表得到[batch, 1]，只去掉最后的单维。 不用squeeze()，避免batch=1时也把batch维删掉。
        bias = self.item_bias(movie_idx).squeeze(-1)
        
        # 4. BPR需要原始分数差，不能先做sigmoid。
        return dot_product + bias
        
    


def bpr_loss(positive, negative, regularization, coefficient):
    """练习3：softplus(negative-positive).mean()+coefficient*regularization。

    regularization为本批被查到的u/i+/i-向量和正负bias的平方和除以batch。
    调用方已构造该标量；本函数不得detach，不先sigmoid，不手算log以免溢出。
    """
    # TODO：数值稳定的BPR项 + L2项，返回可反传的标量Tensor。
    # 1. softplus(-x)等价于-log(sigmoid(x))。
    # 此处x=s_pos-s_neg，所以softplus的输入是s_neg-s_pos。
    # 使用稳定实现，避免极端分数时log(0)或exp溢出。
    ranking_loss = torch.nn.functional.softplus(negative - positive).mean()

    # 2. regularization已在train_epoch中按batch归一化，不能再次除batch。
    # 保留Tensor计算图：此处不能调用item()/detach()/float()。
    return ranking_loss + coefficient * regularization

    


def train_epoch(model, loader, optimizer, coefficient=1e-5):
    """练习4：一轮训练，返回按样本数加权平均的float loss。

    loader每批为连续索引(u,pos,neg)；搬到model所在device。空loader报ValueError。
    每批只正反向一次，检查loss有限；非有限抛ValueError，不执行step。
    """
    # TODO 1：model.train()；循环取批，转device，optimizer.zero_grad()。
    # TODO 2：model(u,pos)、model(u,neg)，取本批向量/bias构造上述正则标量。
    # TODO 3：调用bpr_loss，检查finite，backward，再optimizer.step()。
    # TODO 4：累加loss.item()*batch_size并除以总样本数，禁止返回最后一批loss。
    # 1. 切换训练模式。参数所在设备是本轮计算的目标设备。
    model.train()
    device = next(model.parameters()).device
    total_loss = 0.0
    total_examples = 0
    
    for user_idx, positive_idx, negative_idx in loader:
        # 2. DataLoader输出连续索引long张量；与模型放到同一设备。
        user_idx = user_idx.to(device)
        positive_idx = positive_idx.to(device)
        negative_idx = negative_idx.to(device)
        batch_size = user_idx.size(0)
        if batch_size == 0:
            continue
        
        # 3. PyTorch默认累积梯度，每个batch开始前必须清零。
        optimizer.zero_grad(set_to_none = True)
        positive_scores = model(user_idx, positive_idx)
        negative_scores = model(user_idx, negative_idx)
        
        # 4. 本项目按出现的训练三元组计算批正则，重复索引照样计入。 用户向量每个三元组计一次；正负物品向量和bias各计一次。
        user_vectors = model.user_vectors(user_idx)
        positive_vectors = model.item_vectors(positive_idx)
        negative_vectors = model.item_vectors(negative_idx)
        positive_bias = model.item_bias(positive_idx)
        negative_bias = model.item_bias(negative_idx)
        regularization = (
            user_vectors.square().sum()
            + positive_vectors.square().sum()
            + negative_vectors.square().sum()
            + positive_bias.square().sum()
            + negative_bias.square().sum()
        ) / batch_size
        
        # 5. 只调用一次损失和反传；非有限loss不能执行参数更新。
        loss = bpr_loss(
            positive_scores, negative_scores, regularization, coefficient
        )
        if not torch.isfinite(loss).item():
            raise ValueError("Invalid loss value")
        loss.backward()
        optimizer.step()
        
         # 6. 各batch大小可能不同；先恢复每批样本损失总和，再全轮除样本数。 item只用于日志累计，不用于构造参与反传的loss。
        total_loss += loss.item() * batch_size
        total_examples += batch_size
         
    if total_examples == 0:
        raise ValueError("Cannot compute average loss over empty dataset")
    return total_loss / total_examples

        
        
        
        
        

def score_all(model, user_index, history_indices=(), history_weights=None):
    """练习5：返回[num_items] Tensor，顺序与item_vectors一致，含bias。

    已知用户使用冻结user向量，历史不改变该向量；未知用户用历史物品向量均值，
    明确属于history_embedding启发式。无已知历史的未知用户返回None。
    调用model.eval()并在no_grad内执行；未知历史索引已由外壳过滤。
    """
    # TODO：选用户向量或历史向量均值；全库矩阵乘法加bias，不创建U×I矩阵。
    # 1. 推理模式和关闭自动求导需要同时处理。
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        if user_index is not None:
            # 2. 0也是合法已知用户索引，所以不能写if user_index。
            index = torch.tensor(user_index, dtype = torch.long, device = device)
            user_vector = model.user_vectors(index)
        else:
            # 3. 外壳已完成时间截断、正状态筛选、最近100个种子和映射过滤。 本函数只计算均值，不把未知用户伪装成用户索引0。
            history = list(history_indices)
            if not history:
                return None
            indices = torch.tensor(history, dtype = torch.long, device = device)
            vectors = model.item_vectors(indices)
            if history_weights is None:
                user_vector = vectors.mean(dim=0)
            else:
                weights = torch.tensor(history_weights, dtype=vectors.dtype, device=device)
                user_vector = (vectors * weights[:, None]).sum(dim=0) / weights.sum()
            
        # 4. [num_items, dimension] @ [dimension] -> [num_items]。  仅为一个用户算全库，不构造全用户×全电影矩阵。
        scores = model.item_vectors.weight @ user_vector
        bias = model.item_bias.weight.squeeze(-1)
        return scores + bias


class MFRecall:
    def __init__(self, model, user_ids, item_ids, threshold=4., allowed_ids=None):
        self.model = model
        self.user_ids, self.item_ids = list(user_ids), list(item_ids)
        self.users = {u: i for i, u in enumerate(self.user_ids)}
        self.items = {m: i for i, m in enumerate(self.item_ids)}
        self.positive_threshold = threshold
        self.allowed_ids = set(self.item_ids) if allowed_ids is None else set(self.item_ids)&set(allowed_ids)

    def recall(self, context, limit, as_of):
        if context.as_of != as_of:
            raise ValueError("as_of must match UserContext")
        seeds = select_seeds(context.history, as_of, self.positive_threshold)
        indices = [self.items[s.movie_id] for s in seeds if s.movie_id in self.items]
        weights = [s.weight for s in seeds if s.movie_id in self.items]
        if context.history.attrs.get('online_seed_weights'):
            values = score_all(self.model, self.users.get(context.dataset_user_id), indices, weights)
        else:
            values = score_all(self.model, self.users.get(context.dataset_user_id), indices)
        if values is None:
            return []
        scores = values.detach().cpu().numpy()
        if scores.shape != (len(self.item_ids),) or not np.isfinite(scores).all():
            raise ValueError("Invalid MF full-catalog scores")
        ranked = sorted(self.item_ids, key=lambda m: (-float(scores[self.items[m]]), m))
        ids = select_candidates(ranked, self.allowed_ids, build_seen(context.history, as_of), limit)
        source = "mf" if context.dataset_user_id in self.users else "history_embedding"
        return [RecallHit(m, source, float(scores[self.items[m]]), rank)
                for rank, m in enumerate(ids, 1)]

    def save(self, path, manifest):
        from ...mf_store import save_mf
        save_mf(path, self, manifest)


def initialize_training(a, config, device):
    """固定种子与局部映射；零正反馈用户不参加梯度训练。"""
    torch.manual_seed(config.seed)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu")
    histories = build_positive_histories(a, config.positive_threshold)
    if not histories:
        raise ValueError("MF training window has no positives")
    users = sorted(histories)
    items = sorted(int(m) for m in a.movie_raw_id.unique())
    model = MF(len(users), len(items), config.mf.dimension).to(device)
    return MFRecall(model, users, items, config.positive_threshold), histories


def epoch_loader(a, recall, histories, config, epoch):
    pairs = [(u, m) for u in sorted(histories) for m in sorted(histories[u])]
    seen = {int(u): set(int(m) for m in g.movie_raw_id) for u, g in a.groupby("user_raw_id")}
    # 全库已评分用户不具备BPR训练对，显式计入训练日志excluded_saturated_users。
    catalog = set(recall.item_ids)
    eligible = {u for u in histories if catalog-seen[u]}
    pairs = [(u, m) for u, m in pairs if u in eligible]
    if not pairs:
        raise ValueError("No trainable BPR pairs")
    negatives = sample_negative([u for u, _ in pairs], recall.item_ids, seen, config.seed+epoch)
    tensors = [torch.tensor(v, dtype=torch.long) for v in (
        [recall.users[u] for u, _ in pairs], [recall.items[m] for _, m in pairs],
        [recall.items[int(m)] for m in negatives])]
    return DataLoader(TensorDataset(*tensors), batch_size=config.mf.batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(config.seed+epoch), num_workers=0)
