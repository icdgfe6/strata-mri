Continual selective state-space modeling for distinguishing treatment fibrosis from viable breast tumor
======================================================================================================

**STRATA 追踪的是同一个病灶。** 新辅助治疗结束后，乳腺 MRI 上仍可见的区域可能只剩纤维化组织，也可能仍含活肿瘤。

| 治疗前 | 治疗中 | 术前 |
| --- | --- | --- |
| 定位病灶，记录初始体积和强化曲线。 | 在同一病灶上测量体积、强化和扩散的变化。 | 取得最后一次影像测量，并与该病灶的手术病理对应。 |

每次访视的十一项输入涵盖病灶体积、强化动力学、边缘锐度、扩散特征、周围与对侧乳腺的强化，以及距前次检查的周数。选择性状态空间模型沿访视顺序更新病灶表示，并在不同中心的数据依次加入时进行持续学习。

公开影像来自 I-SPY2 Imaging Cohort 1 及其 ACRIN-6698 子集、Duke Breast Cancer MRI 和 Breast MRI NACT Pilot。[数据来源](dataset_urls.txt)
