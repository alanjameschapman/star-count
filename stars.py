"""Count the bright points in a huge photo, on CPU cores or on the GPU.

    python stars.py lmc.jpg --cpu 1      # the CPU, one worker
    python stars.py lmc.jpg --cpu 2      # the CPU, two workers with one strip of the photo each
    python stars.py lmc.jpg --cpu 4      # the CPU, four workers
    python stars.py lmc.jpg --gpu        # the GPU

Two helpers, which do their one job and stop:

    python stars.py --setup              # prepare the GPU code, once, before the first GPU run
    python stars.py lmc.jpg --preview    # save a small before-and-after crop and print a link to it

The counting code is identical for all of them. Only the two imports change.
"""
import os
import sys
import time
from multiprocessing import get_context

import numpy
from PIL import Image



def count_cpu_cores():
    """Count the CPU's real cores. Linux lists each thread as its own CPU, so count unique cores."""
    cores, chip = set(), "0"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("physical id"):
                chip = line.split(":")[1].strip()
            elif line.startswith("core id"):
                cores.add((chip, line.split(":")[1].strip()))
    except OSError:
        pass
    return len(cores) or os.cpu_count()


USE_GPU = "--gpu" in sys.argv or "--setup" in sys.argv
CPU_CORES = count_cpu_cores()      # the powerful workers, e.g. 2
CPU_THREADS = os.cpu_count()       # the threads those cores juggle between them, e.g. 4

WORKERS = int(sys.argv[sys.argv.index("--cpu") + 1]) if "--cpu" in sys.argv else 1
if not 1 <= WORKERS <= CPU_THREADS:
    sys.exit(f"This CPU has {CPU_CORES} cores running {CPU_THREADS} threads, so --cpu must be between 1 and {CPU_THREADS}.")

if USE_GPU:
    import cupy as xp
    from cupyx.scipy import ndimage
else:
    import numpy as xp
    from scipy import ndimage

OVERLAP = 32  # extra rows read above and below a strip, so strip edges are counted correctly


def show_in_browser():
    """Share the preview folder, and nothing else, on the server's web port, then print the link."""
    import socket
    import subprocess
    from urllib.request import urlopen

    manual = "sudo python3 -m http.server 80 --directory preview"
    try:
        # Port 80 needs sudo. The web server keeps running in the background after this script ends.
        subprocess.Popen(["sudo", "-n"] + manual.split()[1:], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        socket.create_connection(("localhost", 80), timeout=2).close()
    except OSError:
        print(f"Could not start a web server. Start one yourself with: {manual}")
        return
    try:
        address = urlopen("https://checkip.amazonaws.com", timeout=5).read().decode().strip()
    except OSError:
        address = "<this server's IP address>"
    print(f"Open this in your browser: http://{address}/preview.png")
    print("To stop sharing it: sudo pkill -f http.server")


def gpu_name():
    """Ask the NVIDIA driver what the card is called, e.g. Tesla T4."""
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.splitlines()[0].strip()
    except (OSError, IndexError):
        return "unknown card"


def find_stars(image):
    """Mark every pixel that is a local peak, clearly brighter than its surroundings."""
    sharp = ndimage.gaussian_filter(image, 1)           # smooth out pixel noise
    glow = ndimage.gaussian_filter(image, 4)            # the background glow around each pixel
    sharp -= glow                                       # what stands out from that glow
    brightest_nearby = ndimage.maximum_filter(sharp, size=5)
    return (sharp == brightest_nearby) & (sharp > 6)


def count_stars(strip):
    """Count the stars between two rows of the photo."""
    top, bottom = strip
    first = max(top - OVERLAP, 0)
    last = min(bottom + OVERLAP, len(image))
    is_star = find_stars(image[first:last])
    return int(is_star[top - first:bottom - first].sum())


if "--setup" in sys.argv:
    # The first GPU call ever made on a machine builds the GPU code, which takes a few seconds.
    # It is then kept on disk, so doing it here means no GPU run has to wait for it.
    find_stars(xp.zeros((64, 64), dtype=xp.float32)).sum()
    print("GPU code prepared.")
    sys.exit()


# Load the photo as greyscale. (Pillow blocks very large images unless told not to.)
Image.MAX_IMAGE_PIXELS = None
photo = Image.open(sys.argv[1])
photo.draft("L", photo.size)
pixels = numpy.asarray(photo.convert("L"))
height = len(pixels)
print(f"{photo.width} x {photo.height} = {pixels.size / 1e6:,.0f} million pixels")

if "--preview" in sys.argv:
    # Save a small crop from the middle of the photo, plain on the left and
    # with every counted point circled on the right, to check the count by eye.
    from PIL import ImageDraw

    size, zoom = 300, 3
    top, left = height // 2 - size // 2, photo.width // 2 - size // 2
    crop = pixels[top:top + size, left:left + size]
    is_star = find_stars(xp.asarray(crop, dtype=xp.float32))
    rows, columns = numpy.nonzero(is_star.get() if USE_GPU else is_star)

    plain = Image.fromarray(crop).convert("RGB").resize((size * zoom, size * zoom), Image.NEAREST)
    marked = plain.copy()
    draw = ImageDraw.Draw(marked)
    for row, column in zip(rows, columns):
        x, y = column * zoom + zoom // 2, row * zoom + zoom // 2
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 60, 60))

    both = Image.new("RGB", (size * zoom * 2 + 20, size * zoom), "white")
    both.paste(plain, (0, 0))
    both.paste(marked, (size * zoom + 20, 0))
    os.makedirs("preview", exist_ok=True)
    both.save("preview/preview.png")
    print(f"Saved preview.png: {len(rows):,} bright points in a {size} x {size} pixel crop")
    show_in_browser()
    sys.exit()

# Get the photo ready, off the clock: turn it into decimal numbers and, on the GPU,
# copy it into the card's own memory. The timer below covers the counting and nothing else.
image = xp.asarray(pixels, dtype=xp.float32)

if USE_GPU:
    # Also off the clock: the first GPU call prepares the GPU code.
    find_stars(xp.zeros((64, 64), dtype=xp.float32)).sum()

    start = time.perf_counter()
    stars = count_stars((0, height))
    seconds = time.perf_counter() - start
    print(f"GPU ({gpu_name()}): {stars:,} bright points in {seconds:.2f} seconds")
else:
    # Cut the photo into one horizontal strip per worker.
    edges = numpy.linspace(0, height, WORKERS + 1).astype(int)
    strips = list(zip(edges[:-1], edges[1:]))

    with get_context("fork").Pool(WORKERS) as workers:
        start = time.perf_counter()
        stars = sum(workers.map(count_stars, strips))
        seconds = time.perf_counter() - start
    if WORKERS <= CPU_CORES:
        team = f"{WORKERS} worker{'s' if WORKERS > 1 else ''} on {WORKERS} core{'s' if WORKERS > 1 else ''}"
    else:
        team = f"{WORKERS} workers sharing {CPU_CORES} cores"
    print(f"CPU, {team}: {stars:,} bright points in {seconds:.1f} seconds")
