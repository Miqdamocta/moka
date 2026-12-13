# qwenlib

Klien lokal untuk **Qwen2.5 0.5B** (Instruct & Coder) lewat `llama-server`,
dioptimalkan untuk perangkat ini (2 core besar + 2 thread).

Tanpa dependensi eksternal — hanya Python standard library.

## Pasang

Tidak perlu `pip install` (Python sistem diblokir PEP 668). Cukup tambahkan
ke `PYTHONPATH`:

```bash
export PYTHONPATH="$HOME/qwenlib${PYTHONPATH:+:$PYTHONPATH}"
```

Sudah otomatis dimuat oleh `~/.config/qwen-aliases.sh` (dipakai bash/zsh),
dan `qwen` tersedia sebagai fungsi di fish.

## API

```python
from qwenlib import ask, Chat, stop

# sekali tanya
print(ask("Tulis regex untuk email", model="coder", max_tokens=96))

# streaming
ask("Ringkas: ...", stream=True)

# percakapan multi-turn
bot = Chat(model="instruct", system="Jawab singkat dalam bahasa Indonesia.")
print(bot.send("Namaku Moka."))
print(bot.send("Siapa namaku?"))
bot.stop()

# matikan server
stop()
```

### Parameter penting

| Parameter | Default | Keterangan |
|---|---|---|
| `model` | `"instruct"` | `"instruct"`, `"coder"`, atau path `.gguf` |
| `max_tokens` | 160 | batas token jawaban |
| `temperature` | 0.2 | makin besar makin acak |
| `system` | `None` | system prompt |
| `stream` | `False` | cetak token bertahap |

Sampling memakai `top_p=0.9` dan `repeat_penalty=1.15` untuk menekan repetisi.

## CLI

```bash
qwen "Tulis regex email" -m coder
qwen "Ringkas teks ini" --stream
qwen --chat -m coder          # mode percakapan
qwen --stop                   # matikan server
```

Opsi: `-m/--model`, `-n/--max-tokens`, `-t/--temperature`, `-s/--system`,
`--stream`, `--chat`, `--stop`.

## Environment

| Variabel | Default | Fungsi |
|---|---|---|
| `QWEN_PORT` | `8081` | port server |
| `QWEN_CTX` | `1024` | context size |
| `QWEN_THREADS` | `1` | jumlah thread (hemat CPU) |
| `QWEN_PRIO` | `-1` | prioritas proses (`--prio`, -1 = low) |
| `QWEN_CPUS` | `6,7` | pinning core (`taskset`) |
| `QWEN_MODEL_DIR` | `~/models` | lokasi file `.gguf` |
| `QWEN_TIMEOUT` | `180` | timeout request (detik) |
| `QWEN_REPEAT_PENALTY` | `1.15` | penalti repetisi |
| `QWEN_TOP_P` | `0.9` | nucleus sampling |

## Cara kerja

- Server dijalankan malas (lazy) saat panggilan pertama, lalu dipakai ulang.
- Jika model yang diminta berbeda, server di-restart otomatis.
- PID dicatat di `/tmp/qwenlib_<port>.pid`, log di `/tmp/qwenlib_<port>.log`.
- Histori `Chat` dipangkas otomatis agar muat dalam `QWEN_CTX`.
- Server berjalan di background; panggil `stop()` / `qwen --stop` untuk mematikan.

## Catatan performa

Benchmark di perangkat ini (2 core besar, sebelum throttling):

| Konfigurasi | Generation |
|---|---|
| pin `6,7` + 2 thread | ~16 t/s |
| pin `6,7` + 1 thread | ~9.6 t/s |
| tanpa pin + 2 thread | ~7.2 t/s |
| 8 thread | ~0.1 t/s |

Tuning kernel **tidak mungkin** dari proot (governor/sysctl ditolak).
Jika perangkat panas, frekuensi core turun ke ~1.5 GHz dan throughput bisa
anjlok ke ~1.5 t/s; tunggu dingin sebelum benchmark ulang.

## Batasan kualitas

0.5B bukan model pengetahuan. Gunakan untuk:

- snippet pendek, regex, rename, commit message
- ringkas/parafrase teks pendek
- klasifikasi sederhana

Jangan gunakan untuk fakta, desain sistem, atau debugging multi-file.

## Integrasi OpenCode

Model lokal bisa dipakai sebagai provider OpenCode (format OpenAI-compatible).

### 1. Jalankan server

```bash
qwen --serve all --ctx 8192
```

Ini menyalakan dua server:

| Model | Port | Alias |
|---|---|---|
| Instruct | 8081 | `qwen-instruct` |
| Coder | 8082 | `qwen-coder` |

### 2. Konfigurasi provider

Tambahkan ke `~/.config/opencode/opencode.json`:

```jsonc
{
  "providers": {
    "qwen-local": {
      "name": "Qwen Local (Instruct 0.5B)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8081/v1" },
      "models": {
        "instruct": {
          "modelID": "qwen-instruct",
          "limit": { "context": 8192, "output": 512 },
          "capabilities": { "tools": false }
        }
      }
    },
    "qwen-coder": {
      "name": "Qwen Local (Coder 0.5B)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8082/v1" },
      "models": {
        "coder": {
          "modelID": "qwen-coder",
          "limit": { "context": 8192, "output": 512 },
          "capabilities": { "tools": false }
        }
      }
    }
  }
}
```

### 3. Pilih model

```bash
opencode models | grep qwen
opencode run -m qwen-local/instruct "halo"
```

Atau di TUI: `/models` → `qwen-local/instruct` atau `qwen-coder/coder`.

### Catatan penting

- System prompt OpenCode memakai ~4900 token. Context **harus** minimal 8192,
  kalau tidak request ditolak: `request exceeds the available context size`.
- Prompt evaluation hanya ~13 t/s, jadi satu turn pertama bisa **beberapa menit**.
  Ini batas perangkat, bukan konfigurasi.
- Tool calling dimatikan (`"tools": false`) karena model 0.5B tidak andal.
- Server harus hidup sebelum OpenCode mengirim request; kalau mati, panggil
  `qwen --serve all` lagi.

## Auto-startup (Termux:Boot)

Skrip boot ada di `~/.termux/boot/start-qwen.sh`. Termux:Boot menjalankannya
saat perangkat dinyalakan (butuh aplikasi **Termux:Boot** terpasang dan
dibuka sekali setelah instalasi).

Isinya menyalakan dua server secara langsung dari sisi Termux (tanpa proot):

| Server | Model | Port | Alias |
|---|---|---|---|
| instruct | Qwen2.5 0.5B Instruct | 8081 | `qwen-instruct` |
| coder | Qwen2.5-Coder 0.5B | 8082 | `qwen-coder` |

Detail:

- `taskset -c 6,7` + `-t 1` + `--prio -1` + `-c 8192`, `--host 127.0.0.1`.
- Base sengaja di-set hemat CPU: 1 thread (≈0.17 s CPU/token, ~5.4 tok/s)
  dengan prioritas rendah, bukan 2 thread yang ~30% lebih boros.
- `termux-wake-lock` agar Android tidak membekukan proses.
- PID ditulis ke `$PREFIX/tmp/qwenlib_<port>.pid`; `qwen --stop` membaca
  lokasi itu juga, jadi bisa mematikan server yang dinyalakan saat boot.
- Log di `~/.qwen-server/{instruct,coder}.log` dan `boot.log`.
- Idempoten: jika PID masih hidup, server tidak dijalankan dua kali.

Uji manual tanpa reboot:

```bash
bash ~/.termux/boot/start-qwen.sh
```

## Auto-startup tanpa aplikasi tambahan

Android tidak menjalankan aplikasi apa pun saat boot tanpa *boot receiver*
(Termux:Boot) atau root. Karena itu ada jalur kedua yang tidak butuh app:
**server dinyalakan saat Termux dibuka**, dan itu otomatis terjadi sebelum
OpenCode dipakai.

Hook terpasang di dua shell Termux:

- `~/.bashrc`
- `~/.config/fish/config.fish` — **sebelum** baris auto-login proot, supaya
  server dijalankan dari sisi Termux, bukan anak proses proot.

Isinya:

```sh
"$HOME/.local/bin/qwen" --ensure >/dev/null 2>&1 &
```

Perintah `qwen --ensure`:

- hanya menyalakan server yang belum hidup, lalu langsung keluar (~2 detik);
- memakai pidfile + file lock per port, jadi aman walau beberapa shell dibuka
  bersamaan;
- server yang masih loading dianggap hidup (tidak men-spawn duplikat);
- pid/model dicatat di `$TMPDIR/qwenlib_<port>.{pid,model}`.

`qwen --stop` sekarang juga mematikan proses yatim dan menunggu hingga benar-
benar keluar (SIGTERM lalu SIGKILL bila perlu).

Jika perangkat di-root, alternatif boot sejati adalah skrip di
`/data/adb/service.d` (Magisk) yang memanggil `~/.termux/boot/start-qwen.sh`.

## Econome: satu nama, lokal + cloud

`qwen --router` menyalakan gateway di **port 8090**. Semua model diakses lewat
satu endpoint, dan `econome` memilih rute otomatis:

| Permintaan | Rute |
|---|---|
| `econome` / `auto`, prompt kecil & sederhana | lokal: instruct (teks) / coder (kode) |
| `econome`, prompt > `QWEN_ECONOME_LOCAL_TOKENS` (~1800 token) | 9router `eco` |
| `econome` dengan `tools` di request | 9router `eco` |
| `qwen-instruct`, `qwen-coder`, `instruct`, `coder` | lokal, paksa |
| `9router/<id>` | 9router, prefiks dibuang |
| id cloud lain (mis. `gemini/gemini-3.1-flash-lite`) | 9router apa adanya |
| lokal gagal / mati saat `econome` | cloud `eco`, header `X-Qwen-Fallback: 1` |

Header respons: `X-Qwen-Route` (`local`/`cloud`) dan `X-Qwen-Model` (model yang
benar-benar dipakai).

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"econome","messages":[{"role":"user","content":"halo"}],"max_tokens":16}'
```

`qwen --ensure` menyalakan ketiganya: instruct, coder, router, plus gateway
cloud 9router (`--host 127.0.0.1`) bila belum hidup. `qwen --stop` hanya
mematikan model lokal + router; 9router dibiarkan hidup karena juga dipakai
provider OpenCode `9router`.

OpenCode: provider **`qwen-auto/econome`**.

Catatan: routing tetap satu request pada satu waktu (bukan paralel). Prompt
panjang otomatis pindah ke cloud, jadi kualitas tidak dibatasi 0.5B —
tetapi juga berarti keluar dari perangkat.
