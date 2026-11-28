# Real-footage test clip

`black-swan.npz` holds 48 greyscale frames of real video (144 × 256 × 48, `uint8`,
array key `X`, axes `[row, column, frame]`) for trying shearlet3d on something other than
synthetic data:

```sh
python examples/real_clip.py                    # adds noise σ = 30, denoises, writes a report
shearlet3d inspect assets/clips/black-swan.npz
```

## Source and license

- **Video:** "Black swan (Cygnus atratus).webm" by **The Nature Box**, filmed at the Avon
  Valley Adventure and Wildlife Park, UK, 12 August 2014.
  <https://commons.wikimedia.org/wiki/File:Black_swan_(Cygnus_atratus).webm>
- **License:** [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/)
  (CC BY-SA 4.0).
- **Changes made:** taken from the 480p transcode on Wikimedia Commons; 48 frames starting
  at 0:36; scaled from 854 × 480 to 256 × 144 (area filter); converted to greyscale; stored
  as a NumPy array. Made with:

  ```sh
  ffmpeg -ss 36 -i "Black_swan_(Cygnus_atratus).webm.480p.vp9.webm" -frames:v 48 \
         -vf "scale=256:144:flags=area,format=gray" -f rawvideo black-swan.raw
  ```

  then `np.fromfile(..., np.uint8).reshape(48, 144, 256).transpose(1, 2, 0)`.

This clip, and anything adapted from it, is licensed under CC BY-SA 4.0, not under the
MIT/Apache-2.0 license of the shearlet3d code. It is kept in the repository only and is
not part of the Python package.
