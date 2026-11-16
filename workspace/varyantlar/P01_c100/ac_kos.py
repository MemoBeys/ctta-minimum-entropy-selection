#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ac_kos.py — P01 güç bekçisi: komutu yalnız laptop AC'ye takılıyken başlatır ve koşum boyunca denetler.
/sys/class/power_supply/ADP1/online != 1 ise başlatmaz (rc=90); koşum sırasında pile geçilirse çocuğu sonlandırır (rc=90).
Komutun davranışına, argümanlarına ve çıktısına dokunmaz (stdout/stderr aynen geçer).
Kullanım: python ac_kos.py -- <komut...>
"""
import subprocess
import sys
import time

ADP = "/sys/class/power_supply/ADP1/online"


def ac():
    try:
        return open(ADP).read().strip() == "1"
    except OSError:
        return False


def main():
    komut = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if not ac():
        print("[ac_kos] AC GÜÇ YOK (pil) — koşum BAŞLATILMADI", flush=True)
        return 90
    print("[ac_kos] AC güç var; koşum başlıyor", flush=True)
    p = subprocess.Popen(komut)
    while p.poll() is None:
        time.sleep(5)
        if not ac():
            print("[ac_kos] KOŞUM SIRASINDA PİLE GEÇİLDİ — koşum sonlandırılıyor", flush=True)
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
            return 90
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
