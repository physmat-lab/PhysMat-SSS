# PhysMat-SSS — 0 KB 查表实时 4D 解析次表面散射与 20.46M 物理材质小模型（中文企业接入指南）

> 面向国内手游/二次元 3D、数字人带货直播、3D 珠宝美妆电商、ComfyUI AI 短剧管线的降本去塑料感方案  
> **中国企业专线 & 爱发电人民币直购**：https://physmatlab.com/cn-enterprise.html ｜ https://ifdian.net/a/physmatlab

## 核心实测数据（第三方真机基准）
- **UE5.9 4K ProfileGPU 实测**：彻底消除官方屏幕空间次表面散射（SSSS）的 **+64 MB** 显存开销与 **1.73 ms** 后处理耗时（Pass = `0.00 ms`），4K 稳跑 **55.9 FPS**（1% Low 44.7 FPS）；
- **离线物理基准**：相比 PBRT-v4 达到 **9.39x** 效率提升，Blender Cycles 提速 **1.46x**；
- **0 KB 贴图查表**：无需任何预积分 LUT 贴图，可直接运行于移动端 120Hz 手游、数字人直播端与 Web 端 3D 商品看品器；
- **20.46M 轻量逆渲染小模型（40.98 MB FP16）**：普通 CPU 约 `160 ms` 从单张照片直出 5 通道物理贴图（Albedo / OpenGL Normal / Subsurface 薄度 u / Roughness / AO），原生附带 ComfyUI 节点与 Blender 装配脚本。

## 3 分钟快速体验与人民币获取
1. **免费零上传浏览器 PBR 能量守恒校准器**（拖入贴图秒检发黑过曝）：https://physmatlab.com/calibrator.html
2. **开源模型权重下载**：见本仓 [Releases v0.3.1](https://github.com/physmat-lab/PhysMat-SSS/releases/tag/v0.3.1)（非商业研究免费，商业部署支持买断授权）
3. **人民币快速通道（爱发电微信/支付宝秒购）**：https://ifdian.net/a/physmatlab （体验包 ¥129 / 独立买断 ¥1,399 / 团队 10 席 ¥5,699）
4. **大厂与 SaaS OEM 源码买断**：联系 `licensing@physmatlab.com`（支持双向 NDA 与对公专票）。
