import torch
import torch.nn as nn
import torch.nn.functional as F

from pointcept.models.builder import MODELS, build_model
from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point


@MODELS.register_module("PartProtoSeg")
class PartProtoSegmentor(nn.Module):
    """基于原型的点云语义分割器 v5m1版本
    
    =====================================================================================
    核心设计思想：
    =====================================================================================

    2. 【余弦分类】：使用特征与原型的余弦相似度进行分类，避免传统线性分类器的局限
    3. 【对比学习】：通过原型对比损失增强类别间的判别能力
    4. 【多场景支持】：支持按offset分割的多子场景独立处理
    5. 【多重损失】：结合分割损失、对比损失、AF³损失、正交损失的多目标优化
    
    =====================================================================================
    训练流程详解：
    =====================================================================================
    1. 【特征提取】：通过骨干网络(backbone)提取点云特征 [N, C]
    2. 【分类预测】：计算特征与各类别原型的余弦相似度作为分类logits
    3. 【原型更新】：基于当前batch的真实标签，使用EMA方式更新各类别原型
    4. 【损失计算】：
       - seg_loss: 传统分割损失(交叉熵)
       - proto_loss: 原型对比学习损失
       - af3_loss: 自适应前景焦点损失
       - ortho_loss: 原型正交正则损失
    5. 【反向传播】：多重损失加权求和后进行梯度更新

    """

    def __init__(
        self,
        num_classes,                    # 语义类别总数（包括背景类）
        backbone_out_channels,          # 骨干网络输出特征维度
        backbone=None,                  # 骨干网络配置字典
        criteria=None,                  # 主要损失函数配置
        # ================= 原型学习相关参数 =================
        proto_momentum: float = 0.99,   # EMA更新动量：越大越平滑，越小更新越快
        contrast_temp: float = 0.07,    # 对比学习温度：越小分布越尖锐
        contrast_weight: float = 0.2,   # 对比损失权重：平衡分割损失和对比损失
        # ================= 余弦分类器参数 =================
        cos_temp: float = 10.0,         # 余弦相似度温度：放大相似度差异，使softmax更sharp
        # ================= AF³损失参数 =================
        alpha: float = 0.8,             # 前景类别权重：处理类别不平衡
        beta: float = 0.2,              # 背景类别权重
        gamma: float = 2.0,             # 焦点参数：关注难分样本
        lambda_af3: float = 0.5,        # AF³损失权重
        # ================= 其他训练参数 =================
        ignore_index: int = -1,         # 忽略的标签索引（通常用于无效区域）
        eps: float = 1e-4,              # 数值稳定性参数
        warmup_epochs: int = 10,        # 预热轮数：逐渐启用复杂损失
        threshold: float = 0.7,         # 置信度阈值：过滤低质量预测
        af3_grad_detach: bool = True,   # AF³损失是否截断梯度
        proto_grad_detach: bool = True, # 原型梯度截断标志
        lambda_ortho: float = 0.05,     # 正交损失权重
    ):
        super().__init__()
        
        # ================= 核心参数存储 =================
        self.cos_temp = cos_temp                # 余弦分类器温度
        self.ignore_index = ignore_index        # 忽略标签
        self.m = proto_momentum                 # EMA动量参数
        self.t_contra = contrast_temp           # 对比学习温度
        self.w_contra = contrast_weight         # 对比损失权重
        self.ignore_proto_classes = [0]        # 忽略的类别列表（如背景类）
        self.a, self.b, self.g = alpha, beta, gamma  # AF³损失参数
        self.lam_af3 = lambda_af3              # AF³损失权重
        self.eps = eps                         # 数值稳定性
        self.epoch = 0                         # 当前训练轮数
        self.warmup_epochs = warmup_epochs     # 预热轮数
        self.threshold = threshold             # 置信度阈值
        self.af3_grad_detach = af3_grad_detach # AF³梯度截断标志
        self.lam_ortho = lambda_ortho          # 正交损失权重
        self.proto_grad_detach = proto_grad_detach # 原型梯度截断标志

        # ================= 网络组件构建 =================
        # 构建骨干网络（如PointNet、PointNet++等）
        self.backbone = build_model(backbone)
        
        # ================= 原型向量注册 =================
        """
        关键设计：使用register_buffer注册原型向量
        - 确保模型保存/加载时原型被正确处理
        - 原型不参与梯度计算（requires_grad=False）
        - 支持CUDA设备迁移
        - 形状：[num_classes, backbone_out_channels]
        """
        self.register_buffer("prototypes", torch.randn(num_classes, backbone_out_channels))
        # 原型初始化状态跟踪：避免使用未初始化的原型
        self.initialized = torch.zeros(num_classes).bool()

        # ================= 损失函数构建 =================
        # 主要分割损失（通常是交叉熵损失）
        self.criteria = build_criteria(criteria)

    # =====================================================================================
    # 工具方法区域
    # =====================================================================================
    
    @staticmethod
    def _l2(x):
        """L2归一化：将向量投影到单位超球面
        
        数学原理：
            normalized_x = x / ||x||_2
        
        优点：
        1. 消除特征幅度差异的影响
        2. 使余弦相似度计算更稳定
        3. 有助于优化收敛
        
        Args:
            x: 输入特征张量 [..., feature_dim]
            
        Returns:
            归一化后的特征张量，L2范数为1
        """
        return F.normalize(x, dim=1)

    def _cosine_logits(self, feat):
        """计算特征与原型的余弦相似度，转换为分类logits
        
        核心算法：
        1. 将输入特征和原型都归一化到单位球面
        2. 计算点积（等价于余弦相似度）
        3. 乘以温度参数放大差异
        
        数学公式：
            logits[i,j] = cos_temp * (feat[i] · proto[j]) / (||feat[i]|| * ||proto[j]||)
            
        其中归一化后：||feat[i]|| = ||proto[j]|| = 1
        因此：logits[i,j] = cos_temp * (feat[i] · proto[j])
        
        Args:
            feat: 点云特征 [N, C]
            
        Returns:
            logits: 分类预测 [N, num_classes]
            
        温度参数作用：
        - cos_temp越大，相似度差异被放大，softmax分布越尖锐
        - cos_temp越小，相似度差异被压缩，softmax分布越平滑
        """
        return self._l2(feat) @ self._l2(self.prototypes).T * self.cos_temp

    @torch.no_grad()
    def _update_proto(self, feat, label, offset=None, conf=None, threshold=None):
        """使用指数移动平均(EMA)方式更新各类别的原型特征
        
        =====================================================================================
        核心思想：
        =====================================================================================
        原型向量代表每个类别的"标准特征"，通过EMA方式平滑更新：
            proto_new = momentum * proto_old + (1-momentum) * feat_mean_current
            
        这种更新方式的优点：
        1. 避免原型剧烈波动，保持训练稳定性
        2. 融合历史信息，使原型更具代表性
        3. 对噪声和异常值有一定鲁棒性
        
        =====================================================================================
        多场景处理逻辑：
        =====================================================================================
        - 无offset：全局更新，整个batch共同计算每类的特征均值
        - 有offset：按子场景分别更新，每个场景独立计算特征均值后更新原型
        
        Args:
            feat: 点云特征 [N, C]
            label: 真实标签 [N]
            offset: 场景分割偏移量列表，如[1000, 2000, 3000]表示3个场景
            conf: 预测置信度 [N]，用于质量过滤
            threshold: 置信度阈值，只有高置信度预测才参与更新
            
        实现细节：
        1. 遍历当前batch中出现的所有类别
        2. 对每个类别，计算属于该类别的所有点的特征均值
        3. 使用EMA公式更新对应的原型向量
        4. 跳过忽略的类别（如背景类、无效类）
        5. 支持置信度过滤，只有高质量预测参与更新
        """
        if offset is None:
            # ================= 全局更新模式 =================
            # 遍历当前batch中出现的所有类别
            for cls in label.unique():
                if int(cls) == self.ignore_index or int(cls) in self.ignore_proto_classes:
                    continue  # 跳过忽略的类别（如背景类）
                
                # 提取当前类别的样本掩码
                cls_mask = (label == cls)
                cls_conf_mean = conf[cls_mask].mean()
                
                # 置信度过滤：只有高置信度的预测才参与原型更新
                if cls_conf_mean > threshold:
                    cls_feat_mean = feat[cls_mask].mean(0)  # 计算当前类别的特征均值
                    
                    # 首次初始化 vs EMA更新
                    if not self.initialized[cls]:
                        # 首次遇到该类别，直接使用当前均值初始化
                        self.prototypes[cls] = cls_feat_mean
                        self.initialized[cls] = True
                    else:
                        # EMA更新：融合历史信息和当前信息
                        self.prototypes[cls] = self.m * self.prototypes[cls] + (1 - self.m) * cls_feat_mean

        else:
            # ================= 多场景分别更新模式 =================
            for i in range(len(offset)):
                # 计算当前子场景的起始和结束索引
                if i == 0:
                    start = 0
                    end = offset[i]
                else:
                    start, end = offset[i - 1], offset[i]
                
                # 提取当前子场景的特征、标签和置信度
                tmp_feat = feat[start:end]
                tmp_label = label[start:end]
                tmp_conf = conf[start:end]
                
                # 为当前子场景更新原型
                for cls in tmp_label.unique():
                    if int(cls) == self.ignore_index or int(cls) in self.ignore_proto_classes:
                        continue
                    
                    cls_mask = (tmp_label == cls)
                    if cls_mask.sum() > 0:  # 确保该类别在当前子场景中存在
                        cls_feat_mean = tmp_feat[cls_mask].mean(0)  # 子场景内类别均值
                        cls_conf_mean = tmp_conf[cls_mask].mean()
                        
                        # 置信度过滤
                        if cls_conf_mean > threshold:
                            if not self.initialized[cls]:
                                self.prototypes[cls] = cls_feat_mean
                                self.initialized[cls] = True
                            else:
                                # EMA更新原型
                                self.prototypes[cls] = self.m * self.prototypes[cls] + (1 - self.m) * cls_feat_mean

    def _proto_contrast(self, feat, label, offset=None):
        """计算原型对比学习损失
        
        =====================================================================================
        对比学习原理：
        =====================================================================================
        对比学习的核心思想是"拉近相似样本，推远不相似样本"：
        1. 正样本对：特征与其真实类别的原型应该相似度高
        2. 负样本对：特征与其他类别的原型应该相似度低
        
        具体实现：
        1. 计算每个点特征与所有类别原型的相似度矩阵
        2. 使用交叉熵损失，真实类别作为正标签
        3. 温度参数控制分布的尖锐程度
        
        数学公式：
            相似度矩阵: S[i,j] = normalize(feat[i]) · normalize(proto[j]) / temperature
            对比损失: L = -log(exp(S[i,y[i]]) / Σ_j exp(S[i,j]))
            
        其中 y[i] 是点 i 的真实类别标签
        
        Args:
            feat: 点云特征 [N, C]
            label: 真实标签 [N]
            offset: 场景分割偏移量列表，用于多子场景处理
            
        Returns:
            contrast_loss: 原型对比学习损失
            
        温度参数的作用：
        - 温度越低，分布越尖锐，对比效果越强
        - 温度越高，分布越平滑，对比效果越弱
        """
        if offset is None:
            # ================= 全局对比学习 =================
            # 过滤掉忽略的标签和类别
            mask = (label != self.ignore_index) & (~torch.isin(label, torch.tensor(self.ignore_proto_classes, device=label.device)))
            feat, label = feat[mask], label[mask]
            
            if feat.numel() == 0:  # 没有有效样本时返回零损失
                return feat.new_zeros((), requires_grad=True)
            
            # 计算特征与所有原型的相似度矩阵（温度缩放）
            # 形状：[有效样本数, 类别数]
            logits = self._l2(feat) @ self._l2(self.prototypes).T / self.t_contra
            
            # 使用交叉熵损失：鼓励特征与真实类别原型相似，与其他类别原型不相似
            return F.cross_entropy(logits, label)
        else:
            # ================= 多场景分别对比学习 =================
            contrast_losses = []      # 存储每个子场景的对比损失
            total_valid_samples = 0   # 统计总的有效样本数
            
            for i in range(len(offset)):
                # 计算当前子场景的起始和结束索引
                if i == 0:
                    start = 0
                    end = offset[i]
                else:
                    start, end = offset[i - 1], offset[i]
                
                # 提取当前子场景的特征和标签
                tmp_feat = feat[start:end]
                tmp_label = label[start:end]
                
                # 过滤有效样本（排除忽略的标签和类别）
                mask = (tmp_label != self.ignore_index) & (~torch.isin(tmp_label, torch.tensor(self.ignore_proto_classes, device=tmp_label.device)))
                valid_feat, valid_label = tmp_feat[mask], tmp_label[mask]
                
                if valid_feat.numel() > 0:  # 当前子场景有有效样本
                    # 计算对比学习logits
                    logits = self._l2(valid_feat) @ self._l2(self.prototypes).T / self.t_contra
                    # 计算损失（使用sum reduction以便后续平均）
                    tmp_loss = F.cross_entropy(logits, valid_label, reduction='sum')
                    contrast_losses.append(tmp_loss)
                    total_valid_samples += valid_feat.shape[0]
            
            # 计算所有子场景的加权平均损失
            if total_valid_samples > 0:
                return sum(contrast_losses) / total_valid_samples
            else:
                return feat.new_zeros((), requires_grad=True)
            
    # =====================================================================================
    # AF³损失函数区域
    # =====================================================================================
    def _af3_loss(self, logits, target, offset=None):
        """AF³ (Adaptive Focal Foreground) Loss - 自适应前景焦点损失
        
        =====================================================================================
        设计动机：
        =====================================================================================
        点云语义分割面临严重的类别不平衡问题：
        1. 背景类（如地面、天空）占据大部分点
        2. 前景类（如车辆、行人）相对稀少但更重要
        3. 传统交叉熵损失容易被大量简单的背景样本主导
        
        =====================================================================================
        AF³损失原理：
        =====================================================================================
        AF³损失结合了Focal Loss的思想，专门针对前景/背景二分类问题设计：
        
        1. 【前景概率计算】：取所有前景类logit的最大值，通过sigmoid得到前景概率
        2. 【自适应权重】：前景和背景使用不同的权重参数（α, β）
        3. 【焦点机制】：使用γ参数突出难分样本，忽略简单样本
        
        数学公式：
            p = sigmoid(max(logits[:, 1:]))  # 前景概率
            y = (target > 0).float()          # 二分类标签
            
            L = -[α(1-p)^γ * y * log(p) + β*p^γ * (1-y) * log(1-p)]
            
        其中：
        - α: 前景权重，通常较大，重视前景类
        - β: 背景权重，通常较小，降低背景类影响
        - γ: 焦点参数，γ>1时关注难分样本
        
        Args:
            logits: [N,K] 分类预测logits (K>=2, 0=背景类)
            target: [N] 真实标签
            offset: 场景分割偏移量列表，用于多子场景处理
            
        Returns:
            af3_loss: AF³损失值
        """
        if offset is None:
            # ================= 全局AF³损失计算 =================
            # 提取前景类别的最大logit值 [N]
            fg_logits = logits[:, 1:].max(1)[0]  # 排除背景类（索引0）
            
            # 转换为前景概率，并进行数值裁剪保证稳定性
            p = torch.sigmoid(fg_logits).clamp(self.eps, 1 - self.eps)
            
            # 生成二分类标签：前景=1，背景=0
            y = (target > 0).float()
            
            # 过滤有效样本（排除忽略标签）
            valid = target != self.ignore_index
            
            if valid.sum() == 0:  # 没有有效样本
                return logits.new_zeros((), requires_grad=True)

            p, y = p[valid], y[valid]  # 只保留有效样本
            
            # AF³损失计算：自适应前景焦点损失公式
            # 前景损失：α(1-p)^γ * y * log(p) - 当预测前景概率低时损失大
            # 背景损失：β*p^γ * (1-y) * log(1-p) - 当预测前景概率高但实际是背景时损失大
            loss = -(
                self.a * (1 - p).pow(self.g) * y * torch.log(p) +          # 前景损失项
                self.b * p.pow(self.g) * (1 - y) * torch.log(1 - p)       # 背景损失项
            )
            return loss.mean()
        else:
            # ================= 多场景分别AF³损失计算 =================
            af3_losses = []           # 存储每个子场景的AF³损失
            total_valid_samples = 0   # 统计总的有效样本数
            
            for i in range(len(offset)):
                # 计算当前子场景的起始和结束索引
                if i == 0:
                    start = 0
                    end = offset[i]
                else:
                    start, end = offset[i - 1], offset[i]
                
                # 提取当前子场景的logits和标签
                tmp_logits = logits[start:end]  # [sub_N, K]
                tmp_target = target[start:end]  # [sub_N]
                
                # 计算当前子场景的AF³损失
                tmp_fg_logits = tmp_logits[:, 1:].max(1)[0]  # 前景最大logit
                tmp_p = torch.sigmoid(tmp_fg_logits).clamp(self.eps, 1 - self.eps)
                tmp_y = (tmp_target > 0).float()  # 二分类标签
                tmp_valid = tmp_target != self.ignore_index  # 有效样本掩码
                
                if tmp_valid.sum() > 0:  # 当前子场景有有效样本
                    tmp_p_valid, tmp_y_valid = tmp_p[tmp_valid], tmp_y[tmp_valid]
                    
                    # 计算AF³损失（使用sum reduction以便后续加权平均）
                    tmp_loss = -(
                        self.a * (1 - tmp_p_valid).pow(self.g) * tmp_y_valid * torch.log(tmp_p_valid) +
                        self.b * tmp_p_valid.pow(self.g) * (1 - tmp_y_valid) * torch.log(1 - tmp_p_valid)
                    ).sum()  # 对当前子场景求和
                    
                    af3_losses.append(tmp_loss)
                    total_valid_samples += tmp_valid.sum().item()
            
            # 计算所有子场景的加权平均损失
            if total_valid_samples > 0:
                return sum(af3_losses) / total_valid_samples
            else:
                return logits.new_zeros((), requires_grad=True)
            
    # =====================================================================================
    # 正交正则化损失区域
    # =====================================================================================
    def _ortho_loss(self):
        """原型正交正则损失
        
        =====================================================================================
        设计动机：
        =====================================================================================
        在高维特征空间中，不同类别的原型向量可能过于相似，导致：
        1. 类别间界限模糊，分类困难
        2. 特征表示退化，失去判别性
        3. 模型对相似类别容易混淆
        
        =====================================================================================
        正交约束原理：
        =====================================================================================
        通过鼓励不同类别的原型向量保持正交（垂直），最大化类别间的区分度：
        
        数学目标：
            理想情况下，P P^T = I（单位矩阵）
            其中 P 是归一化后的原型矩阵
            
        损失函数：
            L_ortho = ||P P^T - I||²_F
            
        这确保了：
        1. 不同类别原型两两正交（点积为0）
        2. 每个原型向量的模长为1（归一化）
        3. 最大化类别间的角度距离
        
        Returns:
            ortho_loss: 正交正则损失值
            
        实现细节：
        1. 只考虑已初始化且不在忽略列表中的原型
        2. 对原型进行L2归一化
        3. 计算原型矩阵的Gram矩阵 P P^T
        4. 与单位矩阵的Frobenius范数距离作为损失
        """
        # ================= 有效原型筛选 =================
        # 获取已初始化且不被忽略的原型掩码
        initialized_mask = self.initialized  # 已初始化的原型
        ignore_mask = torch.zeros_like(initialized_mask)
        
        # 标记需要忽略的类别（如背景类）
        for cls in self.ignore_proto_classes:
            if cls < len(ignore_mask):
                ignore_mask[cls] = True
        
        # 有效原型：既已初始化又不被忽略
        valid_mask = initialized_mask & (~ignore_mask)
        
        # 至少需要2个有效原型才能计算正交损失
        if valid_mask.sum() <= 1:
            return self.prototypes.new_zeros((), requires_grad=True)
        
        # ================= 正交损失计算 =================
        # 提取有效原型并进行L2归一化
        P = self._l2(self.prototypes[valid_mask])  # [有效类别数, 特征维度]
        
        # 计算Gram矩阵 P P^T
        gram_matrix = P @ P.T  # [有效类别数, 有效类别数]
        
        # 构造目标单位矩阵
        identity = torch.eye(P.size(0), device=P.device)
        
        # 计算正交损失：||P P^T - I||²
        ortho_loss = (gram_matrix - identity).pow(2).mean()
        
        return ortho_loss
    
    # =====================================================================================
    # 主要前向传播函数
    # =====================================================================================
    def forward(self, data_dict):
        """模型前向传播 - 统一的推理接口
        
        =====================================================================================
        多模式运行逻辑：
        =====================================================================================
        根据模型当前状态和输入数据，自动选择合适的运行模式：
        
        1. 【训练模式】(self.training=True, 有segment标签):
           - 执行完整的训练流程
           - 更新原型向量
           - 计算所有损失项
           - 返回损失字典用于反向传播
           
        2. 【验证模式】(self.training=False, 有segment标签):
           - 不更新原型向量
           - 计算损失用于监控
           - 返回预测结果用于指标计算
           
        3. 【测试模式】(self.training=False, 无segment标签):
           - 纯推理模式
           - 只返回分类预测
           - 不计算任何损失
        
        =====================================================================================
        动态权重调整策略：
        =====================================================================================
        训练初期模型不稳定，需要渐进式训练：
        1. 预热阶段：降低复杂损失的权重，专注于基础分割
        2. 正常阶段：逐渐增加对比损失、AF³损失的权重
        3. 稳定阶段：启用正交损失，进一步优化原型结构
        
        Args:
            data_dict: 输入数据字典，包含：
                - "offset": 场景分割偏移量（可选）
                - "segment": 真实标签（训练和验证时必需）
                - "epoch": 当前训练轮数（可选）
                - 其他骨干网络需要的输入数据
                
        Returns:
            根据不同模式返回不同的字典：
            - 训练: dict(loss=总损失, seg_loss=分割损失, proto_loss=原型损失, af3_loss=AF³损失)
            - 验证: dict(loss=验证损失, seg_logits=分类预测, ...)
            - 测试: dict(seg_logits=分类预测)
        """
        # ================= 输入数据解析 =================
        offset = data_dict.get("offset", None)  # 多场景分割偏移量
        epoch = data_dict.get("epoch", self.epoch)  # 当前训练轮数
        self.epoch = epoch

        # ================= 特征提取阶段 =================
        # 通过骨干网络提取点云特征
        point = self.backbone(data_dict)
        feat = point.feat if isinstance(point, Point) else point  # [N, C]
        
        # ================= 分类预测阶段 =================
        # 基于原型的余弦相似度分类
        logits = self._cosine_logits(feat)  # [N, num_classes]

        # ================= 动态权重计算 =================
        # 预热比率：从0渐增到1，控制复杂损失的启用速度
        warmup_ratio = min(epoch / self.warmup_epochs, 1.0)
        
        # 动态调整各损失项权重
        w_contra = self.w_contra * warmup_ratio      # 对比损失权重
        lam_af3 = self.lam_af3 * warmup_ratio        # AF³损失权重
        threshold = 0.5 + 0.2 * warmup_ratio         # 置信度阈值（0.5→0.7）

        # =====================================================================================
        # 训练模式：完整的训练流程
        # =====================================================================================
        if self.training:
            target = data_dict["segment"]  # 获取真实标签 [N]

            # ================= 置信度计算与原型更新 =================
            # 计算预测置信度（最大softmax概率）
            with torch.no_grad():
                conf = F.softmax(logits.detach(), 1).max(1)[0]  # [N]
            
            # 使用EMA方式更新原型（不参与梯度计算）
            self._update_proto(feat.detach(), target.detach(), offset, conf, threshold)
            
            # ================= 损失计算阶段 =================
            # 1. 主要分割损失（交叉熵）
            seg_loss = self.criteria(logits, target)

            # 2. AF³损失（自适应前景焦点损失）
            if self.af3_grad_detach:
                # 截断梯度版本：AF³损失不影响特征学习，只影响分类器
                af3_loss = self._af3_loss(logits.detach(), target, offset)
            else:
                # 完整梯度版本：AF³损失同时影响特征学习和分类器
                af3_loss = self._af3_loss(logits, target, offset)

            # 3. 正交正则损失（预热完成后启用）
            if warmup_ratio >= 1.0:  # 预热完成
                ortho_loss = self._ortho_loss()
                ortho_weight = self.lam_ortho
            else:  # 预热阶段
                ortho_loss = feat.new_zeros((), requires_grad=True)
                ortho_weight = 0.0
            
            # 4. 原型对比学习损失
            if self.proto_grad_detach:
                # 截断梯度版本：原型对比学习不影响特征学习，只影响原型
                proto_loss = self._proto_contrast(feat.detach(), target, offset)
            else:
                # 完整梯度版本：原型对比学习同时影响特征学习和原型
                proto_loss = self._proto_contrast(feat, target, offset)
            
            # ================= 总损失合成 =================
            # 加权组合所有损失项
            loss = (seg_loss +                          # 基础分割损失
                   w_contra * proto_loss +              # 动态权重的对比损失
                   lam_af3 * af3_loss +                 # 动态权重的AF³损失
                   ortho_weight * ortho_loss)           # 条件启用的正交损失
            
            return dict(
                loss=loss,              # 总损失（用于反向传播）
                seg_loss=seg_loss,      # 分割损失（监控用）
                proto_loss=proto_loss,  # 原型对比损失（监控用）
                af3_loss=af3_loss,      # AF³损失（监控用）
                ortho_loss=ortho_loss,  # 正交损失（监控用）
            )

        # =====================================================================================
        # 验证模式：计算损失和预测结果
        # =====================================================================================
        elif "segment" in data_dict:
            target = data_dict["segment"]
            
            # 计算各项损失（用于验证监控）
            seg_loss = self.criteria(logits, target)
            af3_loss = self._af3_loss(logits.detach(), target)  # 验证时总是detach
            proto_loss = self._proto_contrast(feat.detach(), target, offset)
            ortho_loss = self._ortho_loss()
            
            # 组合验证损失
            loss = (seg_loss + 
                   self.w_contra * proto_loss + 
                   self.lam_af3 * af3_loss + 
                   self.lam_ortho * ortho_loss)
            
            return dict(
                loss=loss,              # 验证总损失
                seg_loss=seg_loss,      # 各项损失（用于详细监控）
                proto_loss=proto_loss,
                af3_loss=af3_loss,
                ortho_loss=ortho_loss,
                seg_logits=logits,       # 分类预测（用于计算验证指标）
                feat=feat,
            )

        # =====================================================================================
        # 测试模式：纯推理，只返回预测结果
        # =====================================================================================
        else:
            return dict(
                seg_logits=logits,           
                feat=feat,
            )  # 仅返回分类预测