# spk_asr

RTTM → cắt audio theo segment → ASR → STM → DER / cpWER / tcpWER / WER (S/I/D). Tham số quản lý bằng Hydra (`configs/`).

## Env

| Model | Kích hoạt |
|---|---|
| Whisper, Granite, LightSpeech | `source /home/voice/data/code/VDT_02/baottn/virtual-env/lightspeech-env/bin/activate` |
| Cohere 2.0 | `source /home/voice/data/venvs/cohere/bin/activate` |

Mọi lệnh chạy từ thư mục `spk_asr`:
```bash
cd /home/voice/data/code/VDT_02/baottn/spk_asr
```

## Chạy thử nhanh (copy-paste)

**Ví dụ 1 — kiểm tra pipeline, không cần GPU** (model `dummy`, 1 file của bộ sim):
```bash
source /home/voice/data/code/VDT_02/baottn/virtual-env/lightspeech-env/bin/activate
python run_asr.py benchmark=sim asr-models@asr=dummy 'data.files=[sim_000000_5spk]' output.root=outputs/demo
cat outputs/demo/stm/dummy__diar-gt__A3/sim_000000_5spk.stm | head
```

**Ví dụ 2 — 1 file audio lẻ (phỏng vấn, ~30 phút), không có transcript gốc:**
```bash
# tạo /tmp/phongvan: wav + rttm phải CÙNG TÊN; /tmp riêng từng máy -> chạy lại khi đổi máy
EX=/home/voice/code/thuantn3/LastDiar/4D-Speaker/3D-Speaker/examples
rm -rf /tmp/phongvan && mkdir -p /tmp/phongvan/{wav,rttm,rttm_doverlap,rttm_eres2netv2,rttm_nemotron}
ln -sf /home/voice/code/thuantn3/LastDiar/simulated_data/Record_phong_van_16k.wav /tmp/phongvan/wav/Record_phong_van_16k.wav
ln -sf $EX/Record_phong_van_16k_redimnet2.rttm  /tmp/phongvan/rttm/Record_phong_van_16k.rttm
ln -sf $EX/Record_phong_van_16k_doverlap.rttm   /tmp/phongvan/rttm_doverlap/Record_phong_van_16k.rttm
ln -sf $EX/Record_phong_van_16k_eres2netv2.rttm /tmp/phongvan/rttm_eres2netv2/Record_phong_van_16k.rttm
ln -sf $EX/Record_phong_van_16k_nemotron.rttm   /tmp/phongvan/rttm_nemotron/Record_phong_van_16k.rttm
ls -lL /tmp/phongvan/*/          # phải hiện kích thước cả 5 file

# Whisper + 2 Granite (lightspeech-env)
python run_asr.py -m asr-models@asr=whisper-large-v3-turbo,granite-5-final,granite-4 \
    data.audio_dir=/tmp/phongvan/wav data.rttm_dir=/tmp/phongvan/rttm_doverlap data.rttm_name=doverlap \
    output.root=outputs/phong_van eval.enabled=false

# Cohere (đổi sang env cohere)
source /home/voice/data/venvs/cohere/bin/activate
python run_asr.py asr-models@asr=cohere-transcribe-2.0 \
    data.audio_dir=/tmp/phongvan/wav data.rttm_dir=/tmp/phongvan/rttm_doverlap data.rttm_name=doverlap \
    output.root=outputs/phong_van eval.enabled=false

# xem kết quả dạng hội thoại
awk '{t=""; for(i=6;i<=NF;i++) t=t" "$i; printf "[%7.2f-%7.2f] %s:%s\n",$4,$5,$3,t}' \
    outputs/phong_van/stm/cohere-transcribe-2.0__diar-doverlap__A3/Record_phong_van_16k.stm | head -30
```

**Ví dụ 3 — Viettin-close (41 file, có transcript gốc → tự tính DER / cpWER / tcpWER):**
```bash
python run_asr.py asr-models@asr=whisper-large-v3-turbo
cat outputs/viettin-close/results/summary.md
```

**Ví dụ 4 — benchmark xử lý overlap A1/A2/A3 × M1..M5** (2 bộ aishell 3-5, 5-8; mọi model dùng CHUNG `out_root`):
```bash
OUT=outputs/overlap_bench-2
python run_overlap_bench.py asr-models@asr=whisper-large-v3-turbo     bench.out_root=$OUT   # M1
python run_overlap_bench.py asr-models@asr=lightspeech-offline-60000h bench.out_root=$OUT   # M2
python run_overlap_bench.py asr-models@asr=granite-5-final            bench.out_root=$OUT   # M3
python run_overlap_bench.py asr-models@asr=granite-4                  bench.out_root=$OUT   # M4
source /home/voice/data/venvs/cohere/bin/activate
python run_overlap_bench.py asr-models@asr=cohere-transcribe-2.0      bench.out_root=$OUT   # M5
python run_overlap_bench.py bench.stage=report bench.out_root=$OUT    # chỉ dựng lại bảng
# mở $OUT/results/sim_aishell4_3to5spk_small.html bằng trình duyệt
```

**Ví dụ 5 — nhiều bộ dữ liệu × nhiều nguồn diarization** (`configs/matrix.yaml`):
```bash
python run_matrix.py asr-models@asr=whisper-large-v3-turbo
cat outputs/matrix/summary_all.md
```

## Config

- **Benchmark** `configs/benchmark/`: `viettin-close` (mặc định), `sim` (`benchmark.dataset=<tên bộ>`).
- **Model** `asr-models@asr=`: `whisper-large-v3-turbo`, `whisper-large-v3-turbo-base`, `granite-5-final`, `granite-4`,
  `lightspeech-offline-60000h`, `lightspeech-offline-60000h-ctc-greedy`, `cohere-transcribe-2.0`, `dummy`.
  Granite fine-tune: đặt `asr.prompt` đúng prompt lúc train.
- **Diarization**: `data.rttm_name=gt` (RTTM gốc) | `<tên>` (`<benchmark.dir>/rttm-<tên>`); hoặc `data.rttm_dir=<path>`.
- **Xử lý overlap sau ASR** `approach=` (mặc định **A3**): `A1` giữ nguyên | `A2` overlap đầu/đuôi trùng nội dung → bỏ
  segment ngắn hơn | `A3` → chỉ xoá từ lặp, giữ thời gian | `custom` = dùng `segment.overlap.*`. Ngưỡng khớp: `match.*`.
  Output ghi vào `.../stm/<model>__diar-<diar>__<approach>/`.
- **Segment** (`config.yaml`): ghép cùng speaker cách < 2 s, tối đa 15 s (`segment.merge_gap`, `merge_max_dur`);
  < 0.3 s không decode, ghi `[tiếng nói ngắn]` (`segment.min_dur`); xử lý overlap `segment.overlap.*`.
- **Output**: `output.root`, `output.overwrite=true` để chạy lại (mặc định bỏ qua file đã có). Chuẩn hoá: `eval.normalize.*`.

Output: `<output.root>/stm/<model>__diar-<diar>__<approach>/*.stm`; bảng overlap: `<out_root>/results/<dataset>.{html,csv,txt}`.
