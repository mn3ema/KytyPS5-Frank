#!/usr/bin/env bash
# KytyPS5-Frank on Linux: the counterpart of the Windows release's Play.bat, with the settings
# measured on an AMD Radeon RX 9070 XT (RADV). `cmake --install` puts it next to kyty_emulator.
#
# Usage: ./play.sh [emulator options]. Set GAME below first. Each session's log goes to logs/;
# kyty_log.txt is the newest one.

# The folder of your own dumped game (the one with eboot.bin).
GAME=""

# Full screen: F11 or Alt+Enter while playing. To always start in full screen, uncomment:
FULLSCREEN=()
# FULLSCREEN=(--fullscreen)

# RADV's shader compiler (ACO) miscompiles Wolverine's compute shader dec083415ec94cc6 when its
# instruction scheduler runs: characters and plants are drawn as huge wedge triangles. Building
# that one shader without optimization skips the scheduler. (ACO_DEBUG=nosched hides the bug too,
# but makes RADV turn off all its pipeline caching, so every start recompiles everything.)
export KYTY_DISABLE_OPTIMIZATION_HASHES=dec083415ec94cc6

# Readbacks on the GPU's copy engine, which RADV only exposes with this option (Mesa 26.2 and
# newer; older Mesa: RADV_PERFTEST=transfer_queue).
export RADV_EXPERIMENTAL=transfer_queue

# A write fault unwatches the whole 64 KB block around it instead of one 4 KB page, so the game's
# render thread stops paying for ~1,500 write faults a frame. Frank turned this off after loading
# screens froze on Windows; it has not happened on Linux. If a loading screen hangs, comment it out.
export KYTY_FAULT_GRANULE_KB=64

# Zero-copy zones (KYTY_HOST_ZONES, on by default; on Linux through /dev/udmabuf): keep the main
# zone when a single read crosses its end, instead of dropping it.
export KYTY_ZONE_CROSS_SNAPSHOT=1

# Wolverine's GPU frame pacer (compute shader 7c5c0785877c0999) holds each frame until a set time
# after the previous one ended. The emulator stamps a frame's end when it translates the commands,
# long before the GPU finishes, so in some sessions the pacer spun ~24 ms every frame. The first
# five hashes are Frank's built-in skips, which this line would otherwise replace.
export KYTY_SKIP_SHADER_HASHES=2feed4c0d841a3c4,fc0537b7278db60c,384f47083f0d5e08,29be8047c4e86afe,e6d76d24f59f8015,7c5c0785877c0999

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" || exit 1

# The driver's shader cache next to the emulator, not in ~/.cache shared with every program, and
# bigger than Mesa's 1 GB default: Wolverine's pipelines fill it, and an evicted one stalls the
# game for up to 2 s while the driver compiles it again.
export MESA_SHADER_CACHE_DIR="$PWD/_MesaCache"
export MESA_SHADER_CACHE_MAX_SIZE=${MESA_SHADER_CACHE_MAX_SIZE:-4G}

if [[ ! -f "$GAME/eboot.bin" ]]; then
	echo "Edit play.sh and set GAME to your game folder (the one with eboot.bin)."
	exit 1
fi

# Every session's log is kept in logs/, named by the time it started; kyty_log.txt points to the
# newest. The newest 30 are kept (KYTY_KEEP_LOGS=<n> changes that).
mkdir -p logs
[[ -f kyty_log.txt && ! -L kyty_log.txt ]] && mv -f kyty_log.txt "logs/kyty_log-$(date -r kyty_log.txt +%Y-%m-%d_%H-%M-%S).txt"

# If the emulator closes during "Preparing pipelines" (a driver crash on the first start, for
# example), it starts again and continues, up to 3 times. A close after the game started is final.
for try in 1 2 3; do
	log="logs/kyty_log-$(date +%Y-%m-%d_%H-%M-%S)$([[ $try -gt 1 ]] && echo "-try$try").txt"
	ls -1t logs/kyty_log-*.txt 2>/dev/null | tail -n +"${KYTY_KEEP_LOGS:-30}" | xargs -r -d '\n' rm -f
	ln -sfn "$log" kyty_log.txt
	echo "Starting the emulator (log: $PWD/$log)..."
	./kyty_emulator --game "$GAME" "${FULLSCREEN[@]}" "$@" >"$log" 2>&1
	status=$?
	if [[ $status -eq 0 ]] || grep -q '^\[precompile-wait\]' "$log"; then
		[[ $status -ne 0 ]] && echo "The emulator exited with status $status. See $log."
		exit "$status"
	fi
	[[ $try -lt 3 ]] && echo "The emulator closed during \"Preparing pipelines\" (status $status); starting again..."
done
echo "The emulator closed during the first start three times. See kyty_log.txt."
exit 1
