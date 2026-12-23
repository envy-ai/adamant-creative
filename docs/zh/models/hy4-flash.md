# Hy4-flash Q3_K

[English](../../models/hy4-flash.md)

Adamant 支持单卡、单会话文本和图像推理。42 个 Transformer 块中包含 1 个稠密块和 41 个路由块，
每个路由块从 512 个专家中选择 16 个。模型包保留了下一词元预测块和可选的投影器。
可按需启用推测解码。

## 构建模型包

把 [alesha-pro](https://huggingface.co/alesha-pro/Hy4-flash-Uncensored-GGUF)
提供的两个 Q3_K 分片、方向文件、投影器和许可证放在同一目录中。
再加入 [腾讯](https://huggingface.co/tencent/Hy4-flash) 的 `config.json`。
将 `SRC` 设为该目录，然后在仓库根目录执行以下命令。

```sh
python tools/convert/convert.py \
  --gguf "$SRC/Hy4-flash-Q3_K-00001-of-00002.gguf" --hf-dir "$SRC" \
  --ablation "$SRC/Hy4-flash-refusal-directions.bin" \
  --mmproj "$SRC/mmproj-Hy4-flash-bf16.gguf" \
  --name "Hy4-flash Uncensored Q3_K" --out Hy4-flash-Uncensored-Q3_K.basalt
```

GGUF 包含原始权重。使用 `--ablation` 打包后，每次加载都会启用[残差投影](../precision/hy4-flash.md)。
省略该参数即可保留原始行为。Adamant 从首个分片读取分词器和对话模板。独立分词器的特殊词元后缀不同。

## 启动服务

```sh
basalt serve --model Hy4-flash-Uncensored-Q3_K.basalt --gpu 0 --spec 0 \
  --vision dynamic --max-context 32768 --kv int8-convrot --vram-reserve-mib 2048 --ram-reserve-mib 10240
```

引擎分配上下文后，将排名最高的专家放入剩余显存。其余专家尽量载入内存，超出部分从模型包读取。
请保留安装根目录下的 `data/profiles/hy_v4_flash-43x512.prof`。文件名中的块数包含预测块。
Engram 按行从磁盘读取，建议使用高速固态硬盘。增大上下文会增加 KV 和索引器的显存需求，减少能放入显存的专家数。

使用 `"chat_template_kwargs": {"enable_thinking": false}` 可直接回答。模板支持
`high` 和 `max` 推理级别及专用工具调用格式。

## 图像与提示缓存

使用 `--vision dynamic` 时，内置编码器读取包中的 `vision/mmproj`，在分配专家前预留显存。
只需文本时可省略此参数。请求使用 OpenAI 对话接口的 `image_url` 内容块，支持同一轮中的多张图片。
每张图片先缩放到 32 像素网格，再生成 4 至 4096 个合并图块，每行另加一个换行嵌入。

默认启用提示缓存。引擎复用当前会话中相同的最长前缀，最后一个词元用于计算下一步的输出。
修改问题可以复用之前的图像。图像的网格或嵌入改变时，复用在该图像前停止。
通过 `usage.prompt_tokens_details.cached_tokens` 查看实际复用量。`--prompt-cache 0` 可关闭复用。
使用 `--conversation-cache-mib` 为切换会话时保留的状态设定额外内存预算。

专家按配置文件排名和实际字节数放入显存。每组输入开始时，引擎提前请求各层的 Engram 行，
在对应层用到时才等待。图像行跳过查表，后续文本的哈希计算将图像位置视为填充。

## 提示词处理速度

对于较长的未缓存片段，Adamant 按专家对每个分块的词元分组。GPU 处理一组专家时，同时传输下一组。
注意力计算每批最多 128 行。工作区优先使用预留量之外的空闲显存，也可借用专家缓存末尾的槽位。
在预填充期间，锁页内存中的副本提供被借用槽位的专家数据，并在生成前恢复这些槽位。
若有足够空间容纳驱动程序的管理开销，引擎还会尝试锁定常驻内存的专家以便直接传输。

自动模式从最多 16,384 行开始，根据可用空间缩小分块。少于 192 行的短片段和工作区不足的请求
使用每批八行的小批量路径。可将 `--prefill-chunk-limit` 设为 `512`、`1024`、`2048`、`4096`、
`8192` 或 `16384` 来限制分块大小。设为 `8` 可使用小批量路径作为对照。
参见[对比计划](../benchmarks/hy4-prefill.md)和[精度说明](../precision/hy4-flash.md)。

## 生成速度

CPU 处理未命中的专家，GPU 同时处理常驻专家。以下选项均保留全部路由和原始模型包权重。

- `--expert-retention` 跟踪近期提示词与解码路由。在估计节省时间足以抵消等待时，将锁页内存中的
  热门专家与同层使用较少的 GPU 专家交换。同一进程中布局可跨请求保留。验证时仅根据已提交的锚点学习。
- `--expert-prefetch` 在单行解码时根据实测 PCIe 复制时间和 CPU 等待时间，每层额外暂存最多两个
  未命中的锁页专家。显式启用这两个选项时，带种子的请求同样生效。要固定布局，请使用带排名的模型包，
  启动时加上 `--exp hy4_fixed=1`。
- `--spec 2` 通过内置预测块起草一个词元。窗口大小 2–8 包含锚点。`0` 和 `1` 使用常规生成。
  要减少预测块占用并增加主干槽位，`--exp hy4_mtp_slots=128` 在锁页内存中保留完整的预测专家副本，
  按需暂存未命中专家。范围为 0–512。零使用 16 个可复用的工作槽。默认全部 512 个专家常驻 GPU。
  锁页副本计入 `--resident-budget-gib`。
- `--exp hy4_cpu=1` 在兼容 CPU 上启用 AVX2 门控、上投影和多行下投影优化。
  在逗号分隔的实验参数中添加 `hy4_profile=1` 可查看累计时间和传输计数。

### 长上下文

对纯文本 Q3_K 模型包，先使用自动专家容量，并为锁页内存预留空间。
本例使用一个 GPU 上下文。请使用自己的模型包路径。

```sh
basalt serve --model Hy4-flash-Uncensored-Q3_K.basalt --gpu 0 --spec 0 --vision off \
  --max-context 131072 --kv int8-convrot --vram-reserve-mib 2048 --ram-reserve-mib 10240 \
  --conversation-cache-mib 8192 --expert-retention \
  --exp hy4_compact=1,hy4_cpu=1,hy4_graph=1,hy4_l2=1
```

在此长度下，`hy4_compact=1` 使用 5.72 GiB 锁页历史内存，与对话缓存分开计算。
默认使用 `--kv int8-convrot`。使用 `--kv fp16` 可让两种注意力均采用 FP16，
使用 `--kv f32` 可存储全精度单元。下表列出压缩格式。

| 选项 | 索引缓存行 | 滑动窗口 | 每个索引行的字节数 |
| --- | --- | --- | ---: |
| `--kv fp8` | 带缩放的 FP8 | FP16 | 656 |
| `--kv int8-convrot` | 旋转 INT8 | FP16 | 656 |
| `--kv int4-convrot` | 旋转 INT4 | FP16 | 416 |

旋转格式为实验选项，无论是否使用紧凑存储均可启用。模型文件保持不变。INT8 与 FP8 占用相同空间。
在此模型包上关闭推测解码，使用 131,072 个词元时，INT4 可另释放 360 MiB。降低精度可能改变生成的文本。
比较[精度](../precision/hy4-flash.md)时请固定专家布局，采用相同槽位数和提示词分块。
参见[测量结果](../benchmarks/hy4-decode.md)。
