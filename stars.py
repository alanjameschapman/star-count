"""Count the bright points in a huge photo, on CPU cores or on the GPU.

    python stars.py lmc.jpg --cores 1    # one CPU core
    python stars.py lmc.jpg --cores 2    # two CPU cores, one strip of the photo each
    python stars.py lmc.jpg --threads 4  # every thread the CPU's cores can run
    python stars.py lmc.jpg --gpu        # the GPU

The counting code is identical for all three. Only the two imports change.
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


USE_GPU = "--gpu" in sys.argv
CPU_CORES = count_cpu_cores()      # the powerful workers, e.g. 2
CPU_THREADS = os.cpu_count()       # the threads those cores juggle between them, e.g. 4

if "--threads" in sys.argv:
    WORKERS, UNIT = int(sys.argv[sys.argv.index("--threads") + 1]), "thread"
    if not 1 <= WORKERS <= CPU_THREADS:
        sys.exit(f"This CPU runs {CPU_THREADS} threads, so --threads must be between 1 and {CPU_THREADS}.")
else:
    WORKERS, UNIT = (int(sys.argv[sys.argv.index("--cores") + 1]) if "--cores" in sys.argv else 1), "core"
    if not 1 <= WORKERS <= CPU_CORES:
        sys.exit(f"This CPU has {CPU_CORES} cores, so --cores must be between 1 and {CPU_CORES}. "
                 f"Its cores juggle {CPU_THREADS} threads between them: try --threads {CPU_THREADS}.")

if USE_GPU:
    import cupy as xp
    from cupyx.scipy import ndimage
else:
    import numpy as xp
    from scipy import ndimage

OVERLAP = 32  # extra rows read above and below a strip, so strip edges are counted correctly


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
    last = min(bottom + OVERLAP, len(pixels))
    image = xp.asarray(pixels[first:last], dtype=xp.float32)  # on the GPU, this copies it to the card
    is_star = find_stars(image)
    return int(is_star[top - first:bottom - first].sum())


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
    rows, columns = numpy.nonzero(find_stars(crop.astype(numpy.float32)))

    plain = Image.fromarray(crop).convert("RGB").resize((size * zoom, size * zoom), Image.NEAREST)
    marked = plain.copy()
    draw = ImageDraw.Draw(marked)
    for row, column in zip(rows, columns):
        x, y = column * zoom + zoom // 2, row * zoom + zoom // 2
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=(255, 60, 60))

    both = Image.new("RGB", (size * zoom * 2 + 20, size * zoom), "white")
    both.paste(plain, (0, 0))
    both.paste(marked, (size * zoom + 20, 0))
    both.save("preview.png")
    sys.exit(f"Saved preview.png: {len(rows):,} bright points in a {size} x {size} pixel crop")

if USE_GPU:
    # Setup, off the clock: the first GPU call prepares the GPU code.
    find_stars(xp.zeros((64, 64), dtype=xp.float32)).sum()

    start = time.perf_counter()
    stars = count_stars((0, height))
    seconds = time.perf_counter() - start
    print(f"GPU: {stars:,} bright points in {seconds:.1f} seconds")
else:
    # Cut the photo into one horizontal strip per worker.
    edges = numpy.linspace(0, height, WORKERS + 1).astype(int)
    strips = list(zip(edges[:-1], edges[1:]))

    with get_context("fork").Pool(WORKERS) as workers:
        start = time.perf_counter()
        stars = sum(workers.map(count_stars, strips))
        seconds = time.perf_counter() - start
    print(f"{WORKERS} CPU {UNIT}{'s' if WORKERS > 1 else ''}: {stars:,} bright points in {seconds:.1f} seconds")
