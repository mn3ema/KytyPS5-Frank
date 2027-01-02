# KytyPS5-Frank

> ## ⬇ [Download the latest version](https://github.com/mn3ema/KytyPS5-Frank/releases/latest)
> Get the `win64.zip` under **Assets**. The green **Code** button only gives you the source code.
>
> **v0.6.1 is the last version for Wolverine**, and it will be a while until I resume work on this. Everyone is welcome to use the code, update it and develop it further.

> **Experimental, no support promised.** This is a personal test build. It may crash, and issues may go unanswered.

Hello, this emulator is built with Claude using the open source code from various emulators (I'm not a developer, just trying to help).
I'm testing it only on Marvel's Wolverine for now, the tests are all done on my laptop which has a Core Ultra 9 275HX - RTX 5090 Laptop - 64GB DDR5-5600.
I'm sharing this for anyone who wants to try it and add to it, if you can help us with the issues we're facing that would be awesome.
This is where it stands right now:

## Where it stands (January 2, 2027, v0.6.1)

**Game:** Marvel's Wolverine (PPSA03671, version 01.001.005).

| Scene (RTX 5090 Laptop, Performance mode) | With reflections | Without reflections |
|---|---|---|
| Boss fight in the hangar (Omega Red), start | 34–35 FPS | about 40 FPS |
| Same fight, main part | 28–30 FPS | 34–36 FPS |
| Same fight, second arena (outside) | mid-20s | 30–33 FPS |
| New game, first fights (jungle at night) | 26–31 FPS | about 38 FPS |
| Bar, standing still (v0.6.1) | about 20 FPS | about 21 FPS |
| Bar, turning the camera at full speed (v0.6.1) | about 14 FPS | 15–16 FPS |

The fight and jungle rows were measured with v0.6. Averages over whole stretches, frame generation off. For comparison: v0.4 ran the jungle gameplay at 18–21 FPS.

Target: 60 FPS in Performance mode, 30 in Fidelity.

### New in v0.6.1 (January 2)

**Fixed**
- **Crash in a cinematic.** The graphics card hung at the same point every time ("device lost"): the game was told the card had finished before it really had, and reused memory that was still being read.
- **Black flashes on clothes, bodies, walls and floors** while the character or the camera moves.

**Speed**
- Turning the camera fast is quicker: from about 10 to about 14 FPS in the bar, the heaviest place tested, with reflections on. Without reflections it is 15–16.
- New textures are prepared beside the busiest thread instead of on it, and textures that were thrown away a moment ago are kept for a while instead of being loaded again each time they come back into view.
- Standing still in the same place: about 20 FPS with reflections, 21 without.

Coming from v0.6: copy the new `kyty_emulator.exe` and `run.bat` over the old ones; the prepared shaders stay valid.

### New in v0.6 (December 30)

**Ray-traced reflections**
- Floors and glass now show real reflections. They used to come out black: the shader looked up every material at an empty slot.
- Square blocks of wrong pixels in the floor reflections: fixed.
- Bursts of random colours on floors and glass: fixed. The game was reusing memory the graphics card was still reading.
- Reflections come back within seconds after a load. They could stay hidden for minutes, or for the rest of a long session.
- F9 turns them off and on while playing. In some cinematics it may make no visible difference.

**Speed**
- Two ways to start: `Play without reflections.bat` is the fastest and smoothest; `Play.bat` has reflections.
- Boss fight with Omega Red on the test laptop, frame generation off:

| | With reflections | Without |
|---|---|---|
| Hangar | 28–30 FPS | 34–36 FPS |
| Second arena, outside | mid-20s | 30–33 FPS |

- The game waits only for the last ray trace before it goes on, not for the whole frame: about 4 ms a frame. Without reflections it doesn't wait at all.
- Big slowdowns near fires: fixed. One draw took a random position from unused data and covered the screen hundreds of times (32–100 ms, now under 1 ms).
- Hundreds of small compute jobs a frame are sent to the graphics card in groups instead of one by one, and work is handed over less often.
- Fewer and shorter stops when reflection shaders are rebuilt (up to 0.3 s before).

**Picture**
- White blocks on people and clothes after 10–15 minutes of play: fixed. Two different textures at the same address were treated as one.
- Some tessellated objects were never drawn: fixed.

**Stability and memory**
- The game closing itself from its sound thread: fixed. A sound that has lost its data now plays a moment of silence.
- Memory that kept growing with reflections on, about 0.6 GB on every reload: fixed. It stayed flat in 30-minute runs.
- Fixed a crash when quitting to the title screen, a graphics card hang with reflections on, and endless loops in some compute shaders.
- Tested with three 30-minute runs of the boss fight: no crash.

**Easier to set up**
- Game folder, full screen and frame generation are all in `settings.bat`.

Same shader list as v0.5.1. Coming from an older version: use a new folder. The first start prepares pipelines again (about 11 minutes on the test laptop).

### v0.5.1 (November 26)

- **Fixed: white/grey cloud-shaped blotches on metal** (server racks, metal boxes, Wolverine's belt, parts of the floor). Lights that project a pattern (light cookies) sample cube maps packed into texture arrays of up to 32 cubes, using the GPU's cube addressing (face coordinates, layer = cube × 8 + face). The emulator passed those coordinates to a plain 2D array, so only the first cube of each pack came out right. Such slots are now marked as cubes and their coordinates converted (`KYTY_BINDLESS_CUBE_FACES=0` restores the old way). Game-neutral: any game that samples cube textures this way benefits.
- Coming from v0.5: copy the new `kyty_emulator.exe` over the old one and delete the `_ShaderCache` and `_PipelineCache` folders. The fix changes shaders, so the first start prepares pipelines again (about 15 minutes on the test laptop).

### New in v0.5 (November 25)

- **Fixed: the GPU crash ("device lost") in the opening cinematic**, in about 2 of 3 new games, in the helicopter scene over the island. The water's tessellation shader (domain shader `b9f49649da3973b7`) looped on a garbage count: tessellated pipelines are built whole (not linked from pipeline libraries) but took their descriptors from the descriptor heap, a rule meant for linked pipelines. Pipelines built whole now keep push descriptors (`KYTY_WHOLE_PUSH=0` restores the old way). 0 hangs in 6 new games with the fix.
- **The water and terrain tessellation are back** (they drew nothing when linked from pipeline libraries on NVIDIA).
- **Fixed: the crashes at the start of the cinematics after the truck fight.**
- **Frame generation (FSR 3.1) as an option.** Off when the emulator starts; **F8** turns it on or off at any time, also on the title screen and after quitting back to the main menu. It adds a generated frame between the game's own frames (smoother motion; the game itself does not run faster). `KYTY_FSR3_FG=1` starts with it on, `KYTY_FSR3_FG=0` removes it.
- **Bigger shader list**: it now covers the game up to the forest after the truck fight. The first start prepares it in about 20 minutes on the test laptop (about 5 GB of caches), then the game plays without shader-compile stutter where the list covers it.
- **Title-screen panels**: the shader preparation panel and the frame generation key stay on the title screen until you load a save or start a new game, and come back when you quit to the main menu.

Coming from v0.4 or v0.4.1: use a new folder, or delete the old `_ShaderCache` and `_PipelineCache` folders first (v0.5 builds its caches again).

### v0.4.1 (November 19)

- **Fixed:** the crash "Fatal Error: condition (!m_threaded || size > Chunk::Size)" in `commandScheduler.cpp`, some minutes into gameplay. A command bigger than the recording thread's block size now gets a block of its own. Same shader list and caches as v0.4: copy the new `kyty_emulator.exe` over the old one, or use the full download.
- Error messages name source files from the project root (`src/...`), not the path of the build machine.

### New in v0.4

- **Shader compile stutter mostly gone, even on a first play.** The download ships a shader list for Wolverine; the first start builds it before the title screen ("Preparing pipelines", about 45–50 minutes on the test laptop, resumable; Esc or Cross skips it, with a warning that the game may stutter). In a 10-minute cold run of the opening and first gameplay, 7 shaders still compiled during play, a few milliseconds each (875 in a 40-minute session before). A restart compiles nothing.
- **Graphics pipeline libraries**: one piece per shader stage, prepared ahead and linked in microseconds; fewer shader variants (more state passed per draw); caches carried over between builds.
- **Correct aspect ratio** (black bars instead of a stretched picture) and **borderless full screen** with F11 or Alt+Enter.
- **Fixed:** the "device lost" crash every 20–40 minutes, holes in Wolverine's skin, flickering decals/dirt/cracks, black silhouettes after ~25 minutes, exploded character bodies, an upgrade-menu crash, a crash after ~45 minutes, the PlayGo stop at "Reached end of initial game content installed".
- **Faster:** multi-draw replay working again, readbacks on the copy engine (+15%), merged barriers and other GPU-thread savings.

The full list is in the [v0.4 release notes](../../releases/tag/v0.4).

### Gameplay video (v0.6)

[![Marvel's Wolverine on PC - PS5 Emulator (KytyPS5-Frank v0.6) with Ray Tracing](https://img.youtube.com/vi/fEC7K4CIRoY/maxresdefault.jpg)](https://youtu.be/fEC7K4CIRoY)

Gameplay with v0.6 on the RTX 5090 Laptop, with ray tracing turned on and off while playing (F9).

### Gameplay video (v0.5)

[![Marvel's Wolverine on PC – PS5 Emulator (KytyPS5-Frank v0.5) with Frame Generation](https://img.youtube.com/vi/l7eKDJFNs3Q/hqdefault.jpg)](https://youtu.be/l7eKDJFNs3Q)

Gameplay with v0.5 on the RTX 5090 Laptop, frame generation on (it is off by default; F8 turns it on or off).

Earlier: [v0.3 gameplay video](https://youtu.be/kV5F9csrAUk).

### Screenshots

From v0.2 (FPS is in each window title, Performance mode, RTX 5090 Laptop). Click a picture for full size.

| | |
|---|---|
| ![Title screen, 28 FPS](docs/screenshots/frank/01_title.jpg) | ![Cutscene, 17 FPS](docs/screenshots/frank/02_cutscene.jpg) |
| Title screen, 28 FPS (the red dots are the particle bug below) | Cutscene, 17 FPS |
| ![Cutscene, 20 FPS](docs/screenshots/frank/03_cutscene.jpg) | ![Jungle gameplay, 16 FPS](docs/screenshots/frank/04_jungle.jpg) |
| Cutscene, 20 FPS | Jungle gameplay, 16 FPS |
| ![Jungle gameplay, 16 FPS](docs/screenshots/frank/05_jungle_cliff.jpg) | ![Climbing, 25 FPS](docs/screenshots/frank/06_climbing.jpg) |
| Jungle gameplay, 16 FPS | Climbing, 25 FPS |

**Working:** boots, menus, cutscenes and gameplay, with correct terrain, foliage, lighting and ray-traced passes.

### New in v0.3 (October 21)

- **Faster, most of all when turning the camera.** The game's call shaders (shaders that call functions through per-object tables) were re-resolved on every dispatch: the reuse window (50 ms) was shorter than one frame at 18 FPS, and a shader that can't be compiled was re-processed for every new object only to be refused again. Turning the camera on the first rooftop went from ~13 to ~25 FPS.
- **Host zones and sync skip on by default.** The memory ranges the game writes every frame get a buffer shared with the GPU instead of a page fault per write, and repeated buffer syncs with nothing changed are skipped. Standing FPS up 7–18% depending on the scene. `KYTY_HOST_ZONES=0` / `KYTY_SYNC_SKIP=0` turn them off.
- **Freeze when loading some saves fixed** (the sewer area). The NVIDIA driver never finishes compiling one pipeline there (VS `d1ea70c7117d4d3a`, PS `85892b3b3d0a61ba`). Compiles now run on worker threads with a time limit, and a pipeline that compiles for 30 s is listed in `_ShaderDump/slow_pipelines.txt` and its draws are skipped from then on. Side effect: the blue scent trail in that area doesn't draw yet.
- **Safety net for one kind of GPU hang.** Indirect dispatch sizes are checked on the GPU; a size past the device limits or 4M workgroups becomes an empty dispatch (`[indirect-clamp]` in the log) instead of a job that never ends.
- **Video memory plan follows your card's own VRAM** instead of assuming 16 GB (`KYTY_VRAM_TARGET_MB=14336` restores the old plan).
- **Write-only depth targets** no longer stop the emulator.
- **Diagnostics** (all off unless asked for): the GPU-hang report names the draws and dispatches the GPU was stuck on, a freeze recorder samples busy threads when no frame came for 15 s, and a sampling profiler (`KYTY_SAMPLE`).

### New in v0.2

- **One cause of the GPU hang ~20 s into gameplay fixed.** Two compute shaders (`06544f382c6b0850`, `3378b4a64461d6ca`) overlapped when their barriers were left out; they keep them now (0 hangs in 20 boots with the fix, same FPS). The other rare GPU crash (a shader reading outside any buffer) is still open: in a v0.1/v0.2 comparison on the test laptop, each build crashed once in three runs.
- **Red squares and streaks instead of particles fixed** (title screen, rain, embers). GS user-data slot 28 is zeroed for the particle shader `4efbcf79c36d8adf` (see the old known issue below for the details). `KYTY_PARTICLE_SLOT28=0` turns it off.
- **AMD: black window fixed.** AMD's Windows driver offers Mailbox presentation but shows nothing with it; on AMD GPUs the build now presents with Fifo (found on an RX 7900 XT). `KYTY_AMD_MAILBOX=1` keeps Mailbox.
- **Depth-to-color copies** (from upstream KytyPS5). An AMD tester's build stopped with "unsupported depth register state" at the Sony logo; this may fix it, and if not, the log now names the exact setting. Please send your `kyty_log.txt` if you still hit it.

### What this build changes compared with KytyPS5

Visual fixes:
- **Terrain rendered as flat sand.** Bindless samplers lost their texture key and all used sampler record 0 (point filtering, clamped). The key is now kept.
- **Particle masks missing.** The particle shader samples 2D-array textures through 3D image instructions, as the hardware allows. They were rejected and replaced by a blank texture, so particles drew as squares. They are now read as 2D arrays.
- **Wrong placeholder textures** after bindless slots were freed.

Speed:
- **Hardware denormal flushing** instead of software flushes in every float operation. The heaviest pixel shader went from 5.9 ms to 0.96 ms per frame.
- **No barriers between compute dispatches the game doesn't order**, and no NVIDIA crash-marker per draw. Title screen ~10 → ~20 FPS.
- **Faster tracking of GPU-written memory** (pages processed in runs). Title ~19.5 → ~23, gameplay ~15 → ~17 FPS.
- **Ray-traversal shader loop cap** (dc76e1223a9bf673) so runaway rays stop early. Gameplay ~7 → ~13 FPS at the time.
- **GPU-sized buffers, resource-table reads and shader function expansion** reworked to avoid waiting on the GPU and to reuse work. Function expansion alone was 8% of the command thread.

Stability:
- **Render-thread crash in streaming scenes fixed.** The game asks the memory manager (AMM) to map memory and writes into it shortly after. Each map took ~0.35 ms here, because our table of memory ranges was copied and re-sorted on every change. Batches queued up for half a second, and the game wrote into memory that wasn't mapped yet. The table is now an ordered map, and each batch's unmaps go to the GPU thread in one trip.
- **Fewer stalls when the game frees memory in batches.** Each unmap in a batch made its own round trip to the GPU thread (and its own GPU submission). They now go in one trip per batch: a 512-unmap batch went from 58 ms to about 7 ms.
- **Game threads no longer wait on buffer copies.** The GPU thread held the memory locks while it copied whole buffers from guest memory, up to 64 ms, and the game's main, render and job threads waited on those locks. The copy now runs after the locks are released.
- **BVH refit "device lost" fixed.** It came from reads of data still being downloaded.
- **Many diagnostics, all off by default:** frame timeline, GPU timing, crash reports that name the guest memory mapping, shader probes.

## Can I use it with other games?

You can try, but this build is only tuned and tested for Marvel's Wolverine. Another game may run badly, show broken graphics or not start at all. For other games, the original [KytyPS5](https://github.com/KytyPS5/KytyPS5) is usually the better place to start.

If you want to try it anyway:

- **Don't use the Play files.** Their settings are made for Wolverine, and one of them patches its code. Start the emulator directly:

  ```
  kyty_emulator.exe --game "D:\path\to\game folder"
  ```

- **The first run will stutter.** The shader list in the download only covers Wolverine, so another game builds its own shaders as it plays.
- **F9 and the speed gain from turning reflections off only work in Wolverine.** Many of the general crash, texture and speed fixes may help other games, but that is untested.

## Known issues and caveats

- **Tested only on Marvel's Wolverine, and only on an NVIDIA RTX 5090 Laptop.** Nothing new for AMD since v0.4. Intel GPUs and other games are untested.
- **Seen now and then, not solved:** a hard straight edge on puddles, bright green leaves, black textures at camera cuts, an orange streak, missing hair.
- **About 25 GB of memory in use** while playing; 32 GB or more recommended.
- **Short hitches (100–300 ms) when a new area or a lot of new content appears**, also on a restart. They come from the emulator's GPU thread being at its limit, not from shader compiles.
- **First launch is long** and writes a large cache next to the emulator (about 5 GB); caches are per GPU and driver, so a driver update means a new warm-up. Set the NVIDIA shader cache size to Unlimited.
- **A rare GPU hang** in a chain of compute shaders is still open (seen once in a 16-minute session).
- **Cards with 16 GB or less** will run with texture trimming much of the time (the jungle gameplay uses 15–17 GB here).
- **Occasional freeze in some scene changes** (reported in v0.3, for example the drop-off scene; frame counter stuck). Not seen in the v0.4 test runs, but not confirmed fixed. Restarting gets past it.
- **The blue scent trail in the sewer area doesn't draw** (its pipeline never finishes compiling on NVIDIA and is skipped).
- **Red squares and streaks instead of some particles** are worked around since v0.2 (particle shader `4efbcf79c36d8adf`, GS user-data slot 28); the root cause is still open.
- **The download includes a shader list made from the game** (`_ShaderList`, shader code taken from Wolverine). You still need your own legally dumped copy of the game; no game files are otherwise provided or linked.

## Where we're struggling

- **The emulator's GPU thread** (which walks the game's command stream in order) is busy nearly all the time in fights, and the GPU itself needs about 30 ms a frame there. Both have to drop for 60 FPS.
- When a new area appears, the thread is already near its limit, so the extra work shows up as 100–300 ms frames.
- The picture faults listed above could not be reproduced on purpose. A save close to one of them would help.

## How to run

Needs 64-bit Windows 10/11, a CPU with AVX2 (Intel Haswell from 2013 or AMD Zen, and newer) and a Vulkan 1.3 GPU with a recent driver.

1. Download the latest `KytyPS5-Frank-...-win64.zip` from the [Releases](../../releases) page and unzip it to a folder on a drive with plenty of free space (the first start writes a large cache next to the emulator).
2. You need your own legally dumped copy of the game, version 01.001.005. No games or system files are provided or linked.
3. Open `settings.bat` in a text editor (right-click > Edit) and set `GAME` to your game folder, the one that contains `eboot.bin`, for example `set GAME=D:\Games\Wolverine`. If you used an older version, delete its `_ShaderCache` and `_PipelineCache` folders.
4. Double-click `Play without reflections.bat` (fastest) or `Play.bat` (with ray-traced reflections). The first start shows "Preparing pipelines" for a while (about 11 minutes on the test laptop); leave it running and the game starts by itself when it's done. To play at once instead, press Esc or Cross and confirm with Y / Circle (the game may stutter until the rest is prepared in the background).
5. Later starts take under a minute. The log goes to `kyty_log.txt` next to the Play files; please attach it when you report a problem.

Settings are environment variables: to change one, add a line such as `set KYTY_KEEP_ASPECT=0` to `settings.bat`. Use the Play files rather than `launcher.exe`: the game needs the settings in `run.bat`.

### Controls

A game controller should work too (only the keyboard was tested for this release). The keyboard is mapped like this:

| PS5 button | Key | | PS5 button | Key |
|---|---|---|---|---|
| Cross | J | | L1 / R1 | Q / E |
| Circle | L | | L2 / R2 | Z / C |
| Square | K | | L3 / R3 | Left Shift / Left Ctrl |
| Triangle | I | | Options | Enter |
| D-pad | Arrow keys | | Touchpad (left / right) | Backspace / Tab |
| Left stick | W A S D | | Right stick | T F G H |

F7 uses the mouse as the right stick (F7 again releases it). F8 turns frame generation on or off. F9 turns reflections on or off (not in `Play without reflections.bat`). F6 hides the options panel. F11 or Alt+Enter: full screen.

The settings tuned for Wolverine are built in. To start with plain KytyPS5 settings, set the environment variable `KYTY_FRANK_DEFAULTS=0`.

### Building from source

Same as KytyPS5 (see their build instructions); this repository is a fork of it. The tuned changes are on the default branch. On Windows, `build-release.bat` (tuned for your own CPU) and `build-portable.bat` (any AVX2 CPU, used for the download) build with Visual Studio Build Tools, clang-cl and Ninja; set `KYTY_QT_DIR` (Qt 6) and `KYTY_GLSLANG` (glslangValidator) first.

## Credits

- [KytyPS5](https://github.com/KytyPS5/KytyPS5): the base emulator.
- AnyPS5 and the Jetsku fork of KytyPS5: parts of the graphics work.
- Changes in this build were made by Claude (Anthropic) and tested by Mahmoud Neama.

Licensed under GPL-2.0, like KytyPS5.

Not affiliated with Sony Interactive Entertainment or PlayStation.

---

The original KytyPS5 README is in [README-KytyPS5.md](README-KytyPS5.md).
