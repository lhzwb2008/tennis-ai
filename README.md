# QIDO TENNIS AI 智能测评 v3

上传定点球训练录像（侧面，可加背面），得到骨骼分析视频、技术数据和 AI 教练报告。

## 线上
- https://qido.47.93.203.28.sslip.io/
- 服务器目录 `/root/workspace/qido-tennis`，systemd 服务 `qido-tennis`，端口 127.0.0.1:27118
- 更新：在开发机执行 `deploy/push.sh`（不覆盖服务器上的 `.env`、模型、样例、报告）

## 流程与耗时（84 秒 720p 样例，服务器 L20-2Q）
1. 骨骼识别：YOLOv8n-pose 直接跑网络，GPU 上批量取 top-k，再在 CPU 做 NMS，约 17 秒。>60fps 的录像按 60fps 抽帧。
2. 技术数据和六维评分马上出：
   - 击球次数、手腕速度和预估球速（按机位距离换算 km/h）、肘角（引拍→击球→随挥）、重心稳定性 5 级、引拍幅度 3 级
   - 六维（1–5 分，由测量直接算出，见 `pipeline/hexagon.py`）：动作稳定性、重心控制、球速/旋转、步伐移动、击球时机、节奏连贯性
3. 同时进行：
   - 生成骨骼视频（霓虹骨骼、手腕轨迹、肘角、实时速度、击球闪光），约 12 秒
   - 教练点评：只把数据（文字）发给 Cursor Cloud Agent（`grok-4.7`，low + fast），约 10–20 秒。模型只写文字和 NTRP，不改六维分数
4. 报告页可打印成 PDF，链接 `?r=<id>` 可分享。

## 代码
- `pipeline/pose.py` 骨骼识别、选人、补帧、平滑
- `pipeline/metrics.py` 挥拍检测和各项指标
- `pipeline/hexagon.py` 六维评分
- `pipeline/render.py` 骨骼视频
- `pipeline/report.py` + `cursor_client.py` AI 报告
- `pipeline/job.py` 串起整个任务，每一步写一次 `report.json`
- `web/app.py` 接口，`web/static/index.html` 页面

## 本地运行
```bash
cp .env.example .env   # 填 CURSOR_API_KEY / CURSOR_SANDBOX_REPO_URL
./run_web.sh           # http://127.0.0.1:27118
python -m unittest tests.test_metrics tests.test_pose_report tests.test_hexagon
```
需要 ffmpeg。样例视频放 `samples/demo.mp4`，模型放 `models/yolov8n-pose.pt`（没有会自动下载）。
