# Counting stars: CPU vs GPU

Count the bright points in a NASA photo of 257 million pixels, first on CPU cores and then on a GPU, and compare the times. This is the script from the KodeKloud video on parallel processing with KodeBox.

The same counting code runs on both. On the CPU it uses NumPy and SciPy; on the GPU it uses CuPy.

## What you need

- A Linux server with an NVIDIA GPU and its driver installed. On KodeKloud, create a KodeBox server from the **AI on GPU** template.
- Python 3 and git, which that template already has.

## Steps

Run these in the server's terminal, in order.

1. Clone this repo and go into its folder. Copy the address from the green **Code** button above.

   ```bash
   git clone <address of this repo>
   cd <folder it creates>
   ```

2. Create a virtual environment for the Python libraries and switch it on. Your prompt then starts with `(venv)`.

   ```bash
   python3 -m venv ~/venv && source ~/venv/bin/activate
   ```

3. Install the libraries. This takes a few minutes.

   ```bash
   pip install -r requirements.txt
   ```

4. Download the picture from NASA (about 100 MB).

   ```bash
   wget -O lmc.jpg "https://assets.science.nasa.gov/content/dam/science/missions/rst/releases/2026/12/STScI-01M912A0QA0JKBN3A99GAVHWZQ.jpg/jcr:content/renditions/50-Cropped.jpeg"
   ```

5. Prepare the GPU code. The first GPU run on a new server has to build it, which takes a few seconds. Doing it now keeps that wait out of the race.

   ```bash
   python stars.py --setup
   ```

6. See what the script counts. This saves a small crop of the picture, with every counted point circled, and prints a link to open in your browser.

   ```bash
   python stars.py lmc.jpg --preview
   ```

7. Race them.

   ```bash
   python stars.py lmc.jpg --cpu 1
   python stars.py lmc.jpg --cpu 2
   python stars.py lmc.jpg --cpu 4
   python stars.py lmc.jpg --gpu
   ```

## What to expect

These are the results from a KodeBox server with 2 CPU cores (4 threads) and one Tesla T4. Yours will differ slightly.

| Run | Time |
| --- | --- |
| `--cpu 1` | 25.4 seconds |
| `--cpu 2` | 12.4 seconds |
| `--cpu 4` | 10.1 seconds |
| `--gpu` | 0.35 seconds |

The count is about 4.57 million bright points. The GPU count can differ from the CPU count by one, because the two chips round decimals slightly differently.

The timer covers the counting only. Loading the picture, and copying it onto the GPU's memory, happen before the clock starts.

`--cpu` accepts any number up to the threads your CPU runs. Ask for more and the script tells you the limit.

## When you finish

- The preview link is public while its web server runs. Stop it with `sudo pkill -f http.server`.
- Delete the server, or stop it, so it does not keep using credits.

## Image credit

Image: NASA, STScI, Caltech/IPAC. The picture is the Large Magellanic Cloud from the Nancy Grace Roman Space Telescope, and it is downloaded from NASA's site, not stored in this repo. NASA does not endorse this project.
