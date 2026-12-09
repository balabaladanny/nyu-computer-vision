"""Stage 1 (Kaggle): stream the Hugging Face tar once and transcode every 1080p50 clip to a small mp4.
The expensive 1080p decode happens only here. The tar is cut into SHARDS byte ranges so notebooks can run in parallel.
Run: SPLIT=train SHARD=0 SHARDS=5 python transcode.py
AUDIO=1 keeps only the sound track instead (copied as it is, no decoding) -> {SPLIT}_audio/<clip>.m4a"""
import os, subprocess, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SPLIT = os.environ.get('SPLIT', 'train')
SHARD, SHARDS = int(os.environ.get('SHARD', 0)), int(os.environ.get('SHARDS', 1))  # this run does shards SHARD..SHARD_END-1
SHARD_END = int(os.environ.get('SHARD_END', SHARD + 1))                            # of SHARDS equal byte ranges
W, FPS, WORKERS, AUDIO = 640, 25, os.cpu_count(), bool(os.environ.get('AUDIO'))
URL = f'https://huggingface.co/datasets/pxndey/csgy6643-p5/resolve/main/{SPLIT}.tar'
OUT, TMP = f"{SPLIT}_{'audio' if AUDIO else W}", f'/dev/shm/clips{SHARD}'


def transcode(src, dst):
    out = ['-vn', '-c:a', 'copy', dst[:-3] + 'm4a'] if AUDIO else ['-vf', f'fps={FPS},scale={W}:-2', '-an', '-c:v', 'libx264',
                                                                 '-preset', 'veryfast', '-crf', '20', '-g', '25', dst]
    r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src] + out)
    os.remove(src)
    return r.returncode


def open_at(pos):
    return urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={pos}-'}), timeout=120)


def sync(pos):
    """Byte offset of the first clip header at or after `pos` (tar headers sit on 512-byte blocks)."""
    pos -= pos % 512
    r = open_at(pos)
    while True:
        b = r.read(512)
        if len(b) < 512:
            return pos
        if b[257:262] == b'ustar' and b[:100].rstrip(b'\0').endswith(b'.mp4') \
                and sum(b[:148]) + 8 * 32 + sum(b[156:]) == int(b[148:156].strip(b'\0 ') or b'0', 8):
            return pos
        pos += 512


def main():
    os.makedirs(OUT, exist_ok=True), os.makedirs(TMP, exist_ok=True)
    total = int(urllib.request.urlopen(urllib.request.Request(URL, method='HEAD')).headers['Content-Length'])
    pos, END = sync(total * SHARD // SHARDS), total * SHARD_END // SHARDS
    slots, t0, n, nbytes, fails, done = threading.Semaphore(2 * WORKERS), time.time(), 0, 0, [], False
    with ThreadPoolExecutor(WORKERS) as pool:
        while not done:                                    # the download link dies after about an hour: reopen at `pos`
            base, got = pos, 0
            try:
                tar = tarfile.open(fileobj=open_at(base), mode='r|')
                for m in tar:
                    if base + m.offset >= END:             # the next shard starts with this clip
                        done = True
                        break
                    name = os.path.basename(m.name)
                    slots.acquire()                        # do not download faster than we transcode
                    try:
                        data = tar.extractfile(m).read() if m.name.endswith('.mp4') else b''
                        assert len(data) == m.size, 'short read'
                    except BaseException:                  # cut-off download: give the slot back, then reopen
                        slots.release()
                        raise
                    if not data:                           # not a clip
                        slots.release()
                        continue
                    open(f'{TMP}/{name}', 'wb').write(data)
                    pos, got, n, nbytes = base + m.offset + 512 + (m.size + 511) // 512 * 512, got + 1, n + 1, nbytes + m.size
                    pool.submit(transcode, f'{TMP}/{name}', f'{OUT}/{name}').add_done_callback(
                        lambda f, name=name: (slots.release(), f.result() and fails.append(name)))
                    if n % 50 == 0:
                        dt = time.time() - t0
                        print(f'{n} clips  {dt:.0f}s  {n / dt:.2f} clips/s  download {nbytes / dt / 1e6:.0f} MB/s', flush=True)
            except Exception as e:
                print('stream error, reopening:', repr(e)[:100], flush=True)
            done = done or (got == 0 and pos >= total - 4096)      # reached the end of the tar
            if got == 0 and not done:
                time.sleep(10)
    dt = time.time() - t0
    out_gb = sum(os.path.getsize(f'{OUT}/{f}') for f in os.listdir(OUT)) / 1e9
    print(f'DONE {n} clips in {dt:.0f}s ({n / dt:.2f} clips/s), in {nbytes / 1e9:.1f} GB -> out {out_gb:.2f} GB, failed: {fails}')


if __name__ == '__main__':
    main()
