# 挥拍测评后端接口

网站（QIDO）和涨球乐小程序共用一套接口。只有一个区别：小程序上传时传 `brand=zhangqiu`，生成的骨骼视频水印就是「涨球乐」。

服务地址：`https://qido.47.93.203.28.sslip.io`

> 微信小程序的 request / uploadFile 只能访问在小程序后台登记过、已备案的 HTTPS 域名，sslip.io 不行。
> 正式接入时，需要在已备案的域名（例如 yqchen.blog）上加一条反向代理指到这台服务，并把这个域名设为 `PUBLIC_BASE_URL`，这样返回的视频、图片链接也走这个域名。

## 1. 上传并开始分析

`POST /api/analyze`，`multipart/form-data`

| 字段 | 必填 | 说明 |
|---|---|---|
| `side` | 二选一 | 侧面录像文件 |
| `back` | 二选一 | 背面录像文件 |
| `technique` | 否 | `auto`（默认）/ `forehand` / `backhand` / `serve` |
| `player` | 否 | 学员姓名，最多 30 字 |
| `brand` | 否 | `qido`（默认）/ `zhangqiu` |

单个文件不超过 500MB。小程序一次 `wx.uploadFile` 只能传一个文件，所以小程序只传 `side` 一个文件即可。

返回：`{"job_id": "6d8484f5dd5f"}`

## 2. 查进度

`GET /api/jobs/{job_id}`，建议每 1 秒查一次。

```json
{"status": "running", "stage": "render", "progress": 72, "message": "正在生成骨骼视频，AI 同时在写报告…", "queue_position": 0}
```

- `status`：`queued` → `running` → `done` / `error`（失败时 `message` 写原因）
- `stage` 变成 `render` 后，报告接口已经能取到技术数据和六维评分；视频和教练点评稍后补齐。

## 3. 取报告

`GET /api/jobs/{job_id}/report`

主要字段：

| 字段 | 说明 |
|---|---|
| `score` | 综合分（1–5，一位小数），等于六维平均 |
| `hexagon[]` | 六维：`name`、`score`（可能为 null，表示数据不够）、`basis`（测量依据，一句话） |
| `n_swings` | 识别到的击球次数 |
| `views[]` | 每个机位一项 |
| `views[].video_url` | 骨骼分析视频（mp4），生成前为空 |
| `views[].cover_url` | 封面图 |
| `views[].data.summary` | 汇总：`wrist_kmh`、`ball_kmh`（avg/max/min）、肘角、`cog_level`、`takeback_level`、`shot_mix` |
| `views[].data.swings[]` | 逐拍：`contact_t`、`stroke_label`、`wrist_kmh`、`ball_kmh`、肘角、`cog_level`、`takeback_level`、`contact_image_url` 等 |
| `ai.status` | `pending` / `done` / `error` |
| `ai.ntrp`、`ai.headline`、`ai.summary` | NTRP 估计、一句话结论、总评 |
| `ai.dimensions[]` | 六维的文字点评：`name`、`score`、`comment` |
| `ai.strengths` / `ai.problems` / `ai.drills` | 优点 / 问题 / 训练建议 |
| `ai.courses[]` | 课程推荐：`name`、`detail` |

`ai.status` 为 `error` 时，可以调用下面的接口重新生成点评。

## 4. 重新生成教练点评

`POST /api/jobs/{job_id}/ai`，然后继续轮询报告，直到 `ai.status` 不再是 `pending`。
