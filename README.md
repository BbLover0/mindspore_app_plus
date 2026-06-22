# MindSpore inhand 掌中宝
## 软件描述
软件集成了一些用mindspore训练的模型，包括图像分类、目标检测、语义分割等，用于展示mindspore的功能和性能。

## 新增功能：表情识别模块

### 功能简介
新增基于 **FACS（面部动作编码系统）** 的表情识别功能，支持从相册选择图片或拍照识别人脸表情。系统利用 Google ML Kit 提取 133 个面部轮廓点和关键地标，通过几何特征分析实现 7 种基本情绪的识别。

### 支持识别的表情
| 表情 | Emoji | FACS 动作单元 |
|------|-------|---------------|
| 开心 (Happy) | 😊 | AU6 颧骨提升 + AU12 嘴角上提 |
| 惊讶 (Surprise) | 😲 | AU1+AU2 眉抬 + AU5 睁眼 + AU26 张嘴 |
| 悲伤 (Sad) | 😢 | AU1 内眉抬 + AU4 皱眉 + AU15 嘴角下压 |
| 愤怒 (Angry) | 😠 | AU4 皱眉 + AU7 眼睑收紧 + AU23 嘴唇紧闭 |
| 恐惧 (Fear) | 😨 | AU1+AU4 眉抬皱 + AU5 睁眼 + AU20 嘴唇拉伸 |
| 厌恶 (Disgust) | 🤢 | AU9 皱鼻 + AU15 嘴角下压 |
| 平静 (Neutral) | 😐 | 无明显动作单元激活 |

### 技术实现

**整体架构：**
```
图片输入 → ML Kit 人脸检测（精确模式）→ 133点轮廓提取 → FACS几何特征计算 → 情绪分类 → Top-3结果展示
```

**核心技术栈：**
- **人脸检测**: Google ML Kit Face Detection 16.1.5（ACCURATE 模式 + 全轮廓 + 全地标 + 全分类）
- **情感分类**: 自研 FACS 几何特征分类器（`FACSEmotionClassifier.java`）
- **最小人脸尺寸**: 10%画幅（支持远距离小人脸识别）
- **多人脸支持**: 同时检测并分析图片中所有人脸

**提取的面部几何特征：**
| 特征 | 来源 | 情绪关联 |
|------|------|----------|
| 嘴巴张开度 | 上下唇轮廓点垂直距离 | 惊讶、恐惧 |
| 嘴角弧度 | 嘴唇轮廓曲率方向 | 开心（上扬）、悲伤（下沉） |
| 嘴巴宽度 | 左右嘴角间距 | 开心、恐惧 |
| 眉毛高度 | 眉底与眼心垂直距离 | 惊讶（抬高）、愤怒（下压） |
| 眼睛宽高比 | 眼部轮廓高/宽 | 惊讶（睁大）、厌恶（眯眼） |
| 眉间距 | 双眉内端水平距离 | 愤怒（靠拢）、恐惧（皱眉） |
| 头部姿态 | Euler 角（俯仰/偏转/翻滚） | 悲伤（低头）、愤怒（前倾） |
| 微笑概率 | ML Kit 直接分类输出 | 开心 |
| 睁眼概率 | ML Kit 直接分类输出 | 惊讶、悲伤 |

### 使用方式
1. 打开 APP → 进入「视觉」模块 → 点击「表情识别」
2. 选择「相册」从图库选取照片，或点击「拍照」使用相机拍摄
3. 点击「识别」按钮，等待分析完成
4. 查看识别结果：主要表情 + Top-3 概率排名 + 面部特征参考数据

### 模块结构
```
emotionrecognition/
├── src/main/java/com/mindspore/emotionrecognition/
│   ├── EmotionRecognitionActivity.java   # 主界面：图片选择/拍照/识别流程
│   ├── FACSEmotionClassifier.java        # FACS 面部动作编码情绪分类器
│   ├── EmotionModelExecutor.java         # MindSpore Lite 模型推理引擎（备用）
│   └── BitmapUtils.java                  # 图片加载与处理工具类
├── src/main/res/
│   ├── layout/activity_emotion_recognition.xml  # 识别界面布局
│   └── drawable/progressbar.xml                 # 加载动画
└── build.gradle                          # 模块构建配置
```

### 构建环境
| 配置项 | 版本 |
|--------|------|
| Gradle | 7.5 |
| Android Gradle Plugin | 7.4.2 |
| JDK | 17 |
| Android SDK | Platform 30 |
| NDK | 21.3.6528147 |
| Min SDK | 21 |
| Target SDK | 30 |

---

## 软件功能一览

<p align = "center"> 
<img src="image.png" width="50%" height="50%" >
</p>

## 软件问题汇总
1. 问题1：软件只能在arm架构的手机上加载网络模型，在x86虚拟安卓机上无法加载。
   ![alt text](image-1.png)
2. 舞蹈梦工程无法使用，页面显示不齐全。
   ![alt text](image-2.png)
   该页面被设置为了横屏，但是页面是按竖屏设计的所以显示不全，只有半屏。更改后正常显示。
3. Quick Start内容网页都已经失效，打开后为空页面。
   <p align = "center">
   <img src="image-3.png" width="50%" height="50%" >
   </p>




