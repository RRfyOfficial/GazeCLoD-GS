# GazeCLoD-GS: Gaze-Guided Continuous Level of Detail for Gaussian Splatting

Russell Mehta. Final project for CMSC740 Advanced Computer Graphics (Prof. Matthias Zwicker), University of Maryland, Fall 2026.

> This project is built on top of **[CLoD-GS](https://github.com/amap-cvlab/CLoD-GS)** by Cheng et al., which is itself built on **[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)** by Kerbl et al. The eye-tracking recordings come from **[EyeNavGS](https://symmru.github.io/EyeNavGS/)** by Ding et al. CLoD-GS and 3DGS provide the training code, the renderer and the level-of-detail mechanism. What I added is explained below, and all of my code lives in [`gazeclod/`](gazeclod). Full credits are at the [bottom](#credits).

![Plain CLoD-GS vs GazeCLoD-GS, same number of Gaussians](assets/truck_demo.gif)

*A 7-second clip from one person's recorded 60-second walk around the truck in VR, replayed with the same number of Gaussians on both sides. Left is plain CLoD-GS, right is GazeCLoD-GS. The red circle is where this person was looking, and the box in the corner zooms in 3x on that spot. At the top of each side is its quality where the person looks (PSNR against the full-detail render, higher is better), and the chart underneath tracks both numbers as the walk goes on. This person's own eye data was never used to build the heat. It came from 12 other people.*

The full 60-second walk is in [`assets/truck_demo.mp4`](assets/truck_demo.mp4) (12 MB).

## The problem

A Gaussian splat stores a scene as millions of small, soft, see-through 3D blobs called Gaussians. To draw a frame, the GPU sorts the Gaussians in view and blends them together, so a frame costs more the more Gaussians it draws. VR makes this harder, because every frame has to be drawn twice (once per eye) and many times per second.

Level of detail (LOD) means drawing fewer Gaussians when you can't afford all of them. CLoD-GS does this smoothly with one dial for the whole scene. Think of Google Maps hiding small streets as you zoom out. It goes by how far away things are, and it has no idea which streets you care about. In a splat, that means a Gaussian of plain pavement is exactly as safe as a Gaussian of the truck's logo, even though people stare at the logo and barely glance at the pavement.

GazeCLoD-GS adds the missing piece. It uses recordings of real people in VR to learn which Gaussians they actually looked at, and keeps those Gaussians around longer.

## How CLoD-GS decides what to draw

CLoD-GS gives every Gaussian $i$ a learned fade rate $\sigma_i$. At render time, one dial $s$ (the *virtual distance scale*) pretends the camera is $s$ times farther away than it really is, and each Gaussian's opacity $\alpha_i$ fades with that pretend distance:

```math
\text{decay}_i = \exp\left(-\frac{(d_i\, s)^2}{2\,\mathrm{ReLU}(\sigma_i)^2 + 10^{-6}}\right), \qquad \alpha_i' = \alpha_i \cdot \text{decay}_i
```

Here $d_i$ is the Gaussian's distance to the camera divided by the size of the scene (the average distance of all Gaussians from their center). This is the formula as written in their code. A Gaussian is drawn only if its faded opacity clears a bar that also rises with $s$:

```math
\text{keep } i \iff \alpha_i' > 0.005\, s
```

If fewer than 5,000 Gaussians pass, CLoD-GS keeps the 5,000 with the highest faded opacity. Turning $s$ up makes everything fade faster and raises the bar at the same time, so fewer Gaussians get drawn. At $s = 1$ you get full detail.

![CLoD-GS at s = 1, 5 and 15 on a truck test view](assets/clod_dial.jpg)

*Plain CLoD-GS on a held-out truck photo. Going from $s = 1$ to $s = 5$ drops a third of the Gaussians with almost no loss in quality. At $s = 15$ it draws a third as many as at $s = 1$, and the far trees and buildings (zoomed in below) are the first to fall apart because they are farthest from the camera. CLoD-GS only goes by distance and each Gaussian's learned fade rate, so it can't tell whether anyone would look there.*

## What GazeCLoD-GS changes

Instead of one dial $s$ for the whole scene, every Gaussian gets its own knob $s_i$:

```math
s_i = \max\left(1,\ s_{\text{base}}\, e^{-k\, h_i}\right)
```

- $h_i$ is the Gaussian's **heat**, a number from 0 to 1 for how much people looked at it ([next section](#where-the-heat-comes-from)).
- $k$ is how strongly heat counts. With $k = 0$ every Gaussian gets the same $s$, which is plain CLoD-GS. The main results use $k = 4$.
- $s_{\text{base}}$ is the dial for everything else. It is chosen for every frame so GazeCLoD-GS draws the same number of Gaussians as plain CLoD-GS ([Fair comparison](#fair-comparison)).
- The $\max(1, \cdot)$ makes sure no Gaussian is ever drawn with more detail than the full-detail render.

A Gaussian nobody looked at ($h_i = 0$) gets $s_i = s_{\text{base}}$ and fades first. One that everyone looked at ($h_i = 1$) gets $s_{\text{base}}$ divided by $e^4 \approx 55$, so it stays sharp much longer.

The only change to CLoD-GS's own code is 6 lines in `scene/gaussian_model.py` (`get_lod_filter_mask`, marked `GazeCLoD-GS`) so the keep rule accepts one $s_i$ per Gaussian instead of a single number.

## Where the heat comes from

### The eye-tracking data

[EyeNavGS](https://symmru.github.io/EyeNavGS/) recorded people walking around these same scenes in VR with Meta Quest Pro headsets, which can track where your eyes point. For every frame it saves the head pose (position and rotation) and the gaze direction. I use the 24 people recorded at NTHU for each scene.

The recordings use VR's axes (y up, z backward), while the splat uses y down and z forward. Reading the EyeNavGS viewer's source code showed that the fix is a 180° flip around the x axis, $M = \mathrm{diag}(1, -1, -1)$:

```math
C = M\,p, \qquad R = M\,R(q)\,M, \qquad \mathbf{g} = M\,R(q_{\text{gaze}})\,(0, 0, -1)^\top
```

$p$ and $q$ are the recorded eye position and rotation (a quaternion). In the splat, $C$ and $R$ are the camera's position and rotation (the second $M$ flips the camera's own axes the same way), and $\mathbf{g}$ is the gaze direction. To check it, `check_alignment.py` renders people's recorded views with their gaze drawn on top. The views come out upright and the gaze lands on real objects.

![Recorded VR views with gaze circles, truck and playroom](assets/gaze_alignment.jpg)

*Three moments from one NTHU viewer per scene, rendered from the splat at the recorded head pose. The red circle is where they were looking: the truck's logo, an umbrella and a street sign pole on top, a toy on the table, a red binder on the shelf and a light switch below. Black areas in the truck views are sky and street that the original photos never covered, so the splat has nothing there. That's why empty pixels are skipped when measuring quality.*

### Picking the glances

I sample each person's left-eye gaze 10 times per second. While the eye jumps from one target to the next (a saccade) it barely sees anything, so those moments are dropped. A sample counts as a jump if the gaze turns faster than 100° per second:

```math
\frac{\angle(\mathbf{g}_t,\ \mathbf{g}_{t - \Delta t})}{\Delta t} > 100^\circ/\text{s}
```

That leaves about 14,000 glances per scene.

### Scoring one glance

For each glance I render a tiny 48×48 image looking straight down the gaze direction. Only the center of your vision (the fovea, a few degrees wide) sees sharply, so each pixel is weighted by how close it is to that center:

```math
w(p) = \frac{e^{-\theta_p^2 / 2\sigma_f^2}}{\sum_{p'} e^{-\theta_{p'}^2 / 2\sigma_f^2}}, \qquad \sigma_f = 2.5^\circ
```

$\theta_p$ is the angle between pixel $p$ and the gaze direction, $\sigma_f$ sets how wide the center of vision is (not to be confused with CLoD-GS's fade rate $\sigma_i$), and the tiny camera covers $\pm 3\sigma_f$, so 15° across.

A splat image is a front-to-back blend. With the Gaussians sorted from nearest to farthest, pixel $p$ gets the color

```math
C(p) = \sum_i c_i\, \alpha_i(p)\, T_i(p), \qquad T_i(p) = \prod_{j < i} \big(1 - \alpha_j(p)\big)
```

$c_i$ is Gaussian $i$'s color, $\alpha_i(p)$ is how opaque it is at that pixel, and $T_i(p)$ is how much light still gets through the Gaussians in front of it. So $\alpha_i(p) T_i(p)$, its blending weight, is exactly Gaussian $i$'s share of that pixel. A glance gives each Gaussian credit for its share of the weighted center of vision:

```math
\text{heat}_i = \sum_p w(p)\, \alpha_i(p)\, T_i(p)
```

Working this out one Gaussian at a time would be far too slow. The shortcut is that the weighted image is a plain weighted sum of the colors $c_i$, so its derivative with respect to $c_i$ is that share:

```math
\frac{\partial}{\partial c_i} \sum_p w(p)\, C(p) = \sum_p w(p)\, \alpha_i(p)\, T_i(p)
```

The renderer can already compute derivatives like this for training, so one backward pass (the same gradient calculation PyTorch runs during training) gives the heat of all ~2 million Gaussians at once.

### Adding it all up

Every person counts equally. A person's heat is the average over their glances, and the crowd's heat $H_i$ is the sum over people. I build two versions: one aimed along each person's **gaze**, and one aimed along their **head**'s forward direction (which any headset knows, even without eye tracking). Then I add the two together. Gaze alone does best where people look, head direction alone does best over the whole frame on truck, and the sum stays close to the best of each.

Last, the heat is squeezed into $[0, 1]$:

```math
h_i = \min\left(1,\ \frac{H_i}{H_{99}}\right)^{\gamma}, \qquad \gamma = 0.5
```

$H_{99}$ is the 99th percentile of heat among the Gaussians that got any. Dividing by that instead of the maximum stops a few extreme Gaussians from flattening everything else, and the square root ($\gamma = 0.5$) lifts the lukewarm Gaussians a bit.

### What I tried first

My first heat was a simpler "stamp" score. Every glance stamps each Gaussian whose *center* sits near the gaze direction and isn't hidden behind a surface:

```math
H_i = \sum_{\text{glances}} e^{-\theta_i^2 / 2\sigma_f^2}\, v_i
```

$\theta_i$ is the angle between the gaze and the direction to Gaussian $i$'s center, and $v_i = 1$ when the center is no more than 10% deeper than the visible surface at that spot (averaged and summed over people the same way). Its heatmaps looked more convincing, with red on the truck and gray on the pavement. For LOD it was worse. At all but the lightest budget it gained only +0.2 to +1.5 dB where people look (the blending-share score gained +4.7 to +6.8 dB, both at $k = 2$), and it lost up to 5.4 dB over the whole frame. The blending-share score credits the Gaussians that actually make up what people see, including big ones whose centers sit off to the side. It turned out that the heatmap that looks best as a picture was the worse one for LOD.

![Truck heat: rendered view, stamp score, blending-share score](assets/heat_truck.jpg)

*Heat from all 24 NTHU viewers on truck, painted onto each Gaussian (red = most heat, blue = a little, gray = none). The stamp score (middle) lights up the truck and its wheels, which matches where people looked. GazeCLoD-GS uses the blending-share score (right). Each big Gaussian, like a slab of pavement, fills a lot of every glance and scores high on its own, while a detailed object splits its credit across many tiny Gaussians. The log color scale makes it look even redder. Protecting those big Gaussians keeps the scene's structure intact around and behind whatever people look at, which is likely part of why the whole frame improves too.*

<details>
<summary>Same heat figure for playroom</summary>

![Playroom heat: rendered view, stamp score, blending-share score](assets/heat_playroom.jpg)

</details>

## Fair comparison

Both methods have to draw the same number of Gaussians, or one could look better just by drawing more. For each test frame:

1. Run plain CLoD-GS at dial $s$ and count the Gaussians it keeps **in view**: center in front of the camera (depth above 0.2) and inside the field of view plus a 10% margin.
2. Find the smallest $s_{\text{base}}$ where GazeCLoD-GS keeps no more Gaussians in view than that:

```math
s_{\text{base}}^{*} = \min \left\{ s_{\text{base}} \;:\; N_{\text{view}}(s_{\text{base}}) \le N_{\text{view}}^{\text{CLoD}}(s) \right\}
```

Raising $s_{\text{base}}$ can only remove Gaussians, since every $s_i$ goes up and every keep test gets harder. So a binary search works: try a value, count, cut the range in half, repeat.

I count only Gaussians in view because the renderer throws away everything outside the view almost for free. My first version matched the total count instead, and GazeCLoD-GS ended up spending its budget on hot Gaussians behind the camera, sometimes drawing 36% fewer Gaussians in view than CLoD-GS. With matching in view, no GazeCLoD-GS frame in any run keeps more Gaussians in view than plain CLoD-GS, the number the renderer actually draws matches with a median ratio of 1.000 to 1.011 per budget, and at 512×512 the two take about the same time (within 3%). Bigger images are a different story, see [Render time at VR-like sizes](#render-time-at-vr-like-sizes).

## How I measured quality

- **Split:** heat from 12 NTHU viewers (odd user numbers), tested on the other 12 (even), then swapped. Nobody is ever tested against heat that includes their own eyes.
- **Test frames:** one moment every 2 seconds of each test viewer's recording (saccades skipped), using their real head pose and gaze. That gives 721 frames per scene, rendered at 512×512 with a 90° field of view, at five budgets: $s$ = 2, 4, 8, 12 and 16.
- **Reference:** the same model at full detail ($s = 1$). VR views have no real photo to compare against.
- **Regions:** the whole frame, and "where people look", meaning pixels within 5° of that viewer's actual gaze. Empty pixels (opacity below 0.5 in the full-detail render, mostly missing sky) are skipped.
- **Scores:** PSNR, plus SSIM and LPIPS. With pixel values from 0 to 1,

```math
\text{PSNR} = 10 \log_{10} \frac{1}{\text{MSE}}
```

so +3 dB means about half the error and +10 dB means a tenth of it.

- **Statistics:** every gain is paired, the same frame scored with both methods. A viewer's ~30 frames aren't independent, so `stats_people.py` also reports how many of the 24 viewers improve, a 95% range from resampling whole viewers, a sign test, and a pooled gain (the gain of the average error, which the worst frames dominate).
- **Settings:** picked on truck from about eight variants of the heat and $k$, then locked before running playroom, so playroom is a clean test.

## Results

Median PSNR gain of GazeCLoD-GS ($k = 4$, gaze + head heat) over plain CLoD-GS with the same number of Gaussians in view:

| CLoD-GS budget $s$ | Truck, where people look | Truck, whole frame | Playroom, where people look | Playroom, whole frame |
|---|---|---|---|---|
| 2 | +8.0 dB | +6.9 dB | +8.1 dB | +6.0 dB |
| 4 | +6.5 dB | +4.3 dB | +4.2 dB | +3.3 dB |
| 8 | +8.2 dB | +3.4 dB | +3.9 dB | +3.0 dB |
| 12 | +8.5 dB | +1.6 dB | +3.8 dB | +2.2 dB |
| 16 | +6.7 dB | +2.0 dB | +3.2 dB | +0.8 dB |

Where people look, the gain is +3.2 to +8.5 dB, and the whole frame gets better too (+0.8 to +6.9 dB), all with the same number of Gaussians. GazeCLoD-GS wins where people look in 91 to 99% of frames on truck and 85 to 98% on playroom, and all 24 test viewers have a positive median gain at every budget in both scenes. At $s$ = 8 to 16 the 95% ranges over viewers stay between 5.9 and 9.4 dB on truck and between 2.8 and 4.6 dB on playroom. LPIPS and SSIM agree: at $s = 16$, LPIPS where people look drops from 0.021 to 0.007 on truck and from 0.017 to 0.011 on playroom (lower is better), and SSIM there rises from 0.94 to 0.98 and from 0.94 to 0.97, while whole-frame SSIM rises from 0.864 to 0.906 on truck and from 0.955 to 0.960 on playroom.

![Quality vs budget](assets/quality_vs_budget.png)

In the chart, "gaze only" and "head direction only" are the two halves of the heat used on their own. The shuffled control gives the same heat values to random Gaussians. At $s$ = 8 to 16 it loses to plain CLoD-GS where people look (−0.7 to −2.1 dB, for 22 to 24 of 24 viewers), which shows the gain comes from which Gaussians get the heat.

Flipped around, GazeCLoD-GS needs 13 to 35% fewer Gaussians on truck ($s$ = 4 to 16) and 23 to 32% fewer on playroom ($s$ = 8 to 16) to match plain CLoD-GS's quality where people look. In the timing test that made frames 3 to 8% faster at 512×512. The time saving is smaller than the Gaussian saving because part of every frame's cost (like running the keep test over all Gaussians) doesn't shrink, and it disappears at bigger image sizes ([below](#render-time-at-vr-like-sizes)).

On truck, heat from 6 people already gives about 90% of the gain from all 12, and even a single person helps a little (+1.4 to +2.3 dB, averaged over three random picks).

The cost is one extra number per Gaussian: +9.4 MB on truck's 594 MB model (+1.6%) as a 32-bit float, or +0.4% as a single byte. Building a heat file takes about 3 to 4 minutes per scene on a laptop RTX 4070. Working out every $s_i$ takes about 0.1 ms per frame.

There is one weak spot. At the tightest playroom budget ($s = 16$, about 16% of the Gaussians kept on average) the median frame still improves, but a minority of frames lose a lot of the room outside the hot areas. Those frames drag the whole-frame PSNR averaged over all frames down from 28.3 to 24.6 dB (a pooled gain of −3.7 dB, and −0.6 dB at $s = 12$), and whole-frame LPIPS goes from 0.045 to 0.060. A gentler $k = 2$ avoids this, and so does the crowd + photo blend [below](#crowd-heat-plus-photo-importance-exploratory).

![Example frames: full detail, plain CLoD-GS, GazeCLoD-GS](assets/truck_examples.jpg)

*Truck at $s = 16$. I picked these frames because their gain sits at the median. Left: full detail. Middle: plain CLoD-GS. Right: GazeCLoD-GS with the same number of Gaussians in view.*

![Playroom example frames: full detail, plain CLoD-GS, GazeCLoD-GS](assets/playroom_examples.jpg)

*Playroom at $s = 12$, also picked at the median gain, in the same layout.*

### Other ways to pick which Gaussians to keep

The per-Gaussian knob can take any importance score, not just the crowd heat. So I also tried four other ways to set $h_i$, all at $k = 4$ and with the same number of Gaussians in view (`run_e5.bat`):

- **Photo importance** (no people): each Gaussian's average blending weight over the training photos, the kind of score that splat pruning papers use (`photo_heat.py`). It already beats plain CLoD-GS where people look for all 24 viewers, so a good part of the gain comes from the per-Gaussian knob itself. The crowd heat beats it where people look by +0.7 to +1.3 dB (18 to 23 of 24 viewers), but photo importance wins the whole frame on playroom.
- **Fixed foveation** (no people, no eye tracker): protect the Gaussians near the middle of the screen, with the heat falling off over 10° or 20°. It loses to the crowd heat by 5 to 9 dB where people look on truck. Playroom viewers look closer to the middle, so there it wins the typical glance by 0.3 to 2.8 dB, but it falls apart whenever someone looks elsewhere, and it loses the whole frame by 5 to 22 dB for all 24 viewers in both scenes.
- **A live eye tracker:** the blending-share score of only this viewer's glance right now. It beats the crowd heat where people look by +2.7 to +6.7 dB but helps nothing else, so the crowd heat wins the whole frame by 1.1 to 3.2 dB.
- **An oracle** that knows exactly which Gaussians make up the pixels the viewer looks at in that very frame. It gains +24 to +30 dB on truck and +18 to +22 dB on playroom where people look, at no cost to the whole frame, but it needs the full-detail render of that frame, which is exactly what LOD is trying to avoid. So a better heat still has a lot of room to grow.

![Median gain over plain CLoD-GS at s = 12 for each way of setting the heat](assets/baselines_methods.png)

*Median PSNR gain over plain CLoD-GS at $s = 12$, with the 95% range over viewers as whiskers. The hatched bar is the crowd + photo blend from the next section.*

Split by distance from where the viewer looks, the crowd heat's gain is largest right at the gaze point and stays positive past 30°, so the result doesn't hinge on the 5° cutoff. The live eye tracker's gain is gone beyond 10°.

<details>
<summary>Gain by distance from the gaze</summary>

![Median gain over plain CLoD-GS by distance from the gaze, s = 12](assets/baselines_rings.png)

</details>

### Crowd heat plus photo importance (exploratory)

The crowd heat and photo importance protect different Gaussians. Their hottest 10% overlap by only 0.49 on truck and 0.40 on playroom (Jaccard index). So I tried feeding one knob both, with equal weight after scaling each by its own 99th percentile (`run_e6.bat`). The idea came from looking at the results above, so I wrote down the rule and a pass bar before running it: stay within 0.3 dB of the crowd heat where people look, and within 0.3 dB of photo importance over the whole frame, at $s$ = 8 to 16. It passed on truck and narrowly missed on playroom (−0.36 and −0.34 dB where people look at $s$ = 12 and 16). Still, on playroom it beats plain CLoD-GS both where people look (+3.0 to +4.0 dB) and over the whole frame (+3.8 to +4.4 dB) for all 24 viewers, and it fixes the weak spot above. It's the most promising next step, while the main results above stay with the crowd heat alone.

## Render time at VR-like sizes

The main experiment renders 512×512 images, but a VR headset renders much bigger ones (a Quest Pro eye is about 1800×1920). So `timing.py` re-times one moment per test viewer at four sizes on the laptop RTX 4070, with the methods interleaved and every render timed 5 times.

| Image size | Truck: extra time at the same budget | Truck: time saved at equal quality | Playroom: extra time at the same budget | Playroom: time saved at equal quality |
|---|---|---|---|---|
| 512×512 | +1 to +2% | 3 to 6% | +1 to +3% | 4 to 8% |
| 1024×1024 | +1 to +5% | 2 to 3% | +2 to +12% | 0 to 5% |
| 1536×1536 | +1 to +10% | 0 to 3% | +2 to +16% | −3 to +4% |
| 2048×2048 | +1 to +12% | −3 to +2% | +1 to +18% | −5 to +4% |

"Extra time at the same budget" is how much longer GazeCLoD-GS takes than plain CLoD-GS with the same number of Gaussians in view. "Time saved at equal quality" uses the smaller number of Gaussians GazeCLoD-GS needs to match plain CLoD-GS where people look (measured at 512×512). Each range runs from the smallest to the largest value over the budgets, using medians over the 24 test moments, and the extra time is always largest at the tightest budget.

At 512×512 the two take about the same time, and the equal-quality version is 3 to 8% faster. As the image grows, GazeCLoD-GS gets slower than plain CLoD-GS at the same count, and at 2048×2048 the equal-quality time saving is gone. The reason is that counting Gaussians stops being a fair measure of cost at high resolution. Most of the time then goes into blending pixels: on truck, every 100k Gaussians in view cost plain CLoD-GS about 1.2 ms at 512×512 and 3.6 ms at 2048×2048. So a Gaussian that covers more of the screen costs more.

To check that this is what happens, a second timing run (`--tag cover`) also records how many 16×16 pixel tiles the drawn Gaussians touch. The renderer blends every Gaussian into every tile it touches, so this tile count tracks its real workload. Its times come from that second run, so they can differ from the first table by about a percentage point.

| Budget $s$ | Truck: extra tile work | Truck: extra time at 2048×2048 | Playroom: extra tile work | Playroom: extra time at 2048×2048 |
|---|---|---|---|---|
| 2 | +1% | +1% | +3% | +1% |
| 4 | +5% | +3% | +12% | +4% |
| 8 | +12% | +4% | +27% | +9% |
| 12 | +27% | +8% | +39% | +13% |
| 16 | +42% | +12% | +63% | +19% |

With the same number of Gaussians in view, the Gaussians GazeCLoD-GS keeps touch up to 42% more tiles on truck and 63% more on playroom, and the gap grows as the budget tightens, just like the extra time. At 512×512 the extra tile work (up to 35% on truck and 56% on playroom) barely shows up in the time (at most +2% and +4.5%), because the fixed part of each frame dominates. So the Gaussians GazeCLoD-GS keeps really are bigger on screen. That fits how the heat works: the blending-share score gives the most credit to Gaussians that fill a lot of each glance, and those tend to be big. A natural next step is to set the budget by how much of the screen the Gaussians cover instead of how many there are, or to divide each Gaussian's heat by its size.

## Limitations

- I tested two of the 12 EyeNavGS scenes, with crowds from one recording site. Every scene needs its own CLoD-GS training (about 1 hour 40 minutes on my laptop), so I picked two scenes that are as different as possible.
- There's no user study. Every score compares against the full-detail render, not against what people actually notice.
- The gaze was recorded at full detail. With blurrier surroundings in a live system, people might look somewhere else.
- I measured single frames, not flicker or popping over time. The demo video is the only check over time.
- The heat is one fixed number per Gaussian, so parts nobody explored get no help, and each new scene needs a recorded crowd first (photo importance is the fallback).
- I measured quality at 512×512, and at headset resolution GazeCLoD-GS isn't faster ([see above](#render-time-at-vr-like-sizes)).

## What's in this repo

Everything I wrote lives in [`gazeclod/`](gazeclod). The rest is the CLoD-GS code base (which includes the 3DGS code) as of [CLoD-GS commit 1090dfb](https://github.com/amap-cvlab/CLoD-GS/commit/1090dfb), plus the 6-line change to `scene/gaussian_model.py` described above.

| File | What it does |
|---|---|
| `gazeclod/gaze_io.py` | Reads EyeNavGS recordings and moves head and gaze poses into the splat's axes |
| `gazeclod/cam_utils.py` | Cameras for any pose, and gaze-to-pixel projection |
| `gazeclod/common.py` | Model loading and render helpers |
| `gazeclod/check_alignment.py` | Renders a viewer's recorded views with their gaze drawn on top |
| `gazeclod/heatmap.py` | Turns the recordings into per-Gaussian heat (blending-share or stamp score, aimed by gaze or head) |
| `gazeclod/show_heat.py` | Colors the splat by heat |
| `gazeclod/lod_policy.py` | The per-Gaussian $s_i$, budget matching, the odd/even split and the shuffled control |
| `gazeclod/lod_demo.py` | Small demo at a single budget |
| `gazeclod/eval_gaze_lod.py` | The main experiment: every method, budget and score written to a CSV, plus a summary |
| `gazeclod/photo_heat.py` | Photo importance, each Gaussian's average blending weight over the training photos (the no-people comparison) |
| `gazeclod/stats_people.py` | Statistics per viewer from the experiment CSVs: median gain, 95% range from resampling viewers, sign test, pooled gain |
| `gazeclod/plot_results.py` | Quality-vs-budget chart and gain tables (Markdown and LaTeX) from the experiment CSVs |
| `gazeclod/plot_baselines.py` | The comparison chart and the gain-by-distance chart from the comparison CSVs |
| `gazeclod/run_e5.bat`, `run_e6.bat` | Windows launchers for the comparison runs (the Python lines inside work on any OS) |
| `gazeclod/timing.py` | Render-time test at larger, VR-like image sizes |
| `gazeclod/make_examples.py`, `make_video.py` | Example frames figure and the side-by-side video |
| `gazeclod/viewer.py`, `run_viewer.bat`, `run_viewer.sh` | Live interactive viewer |

## Setup

You need an NVIDIA GPU, because the renderer is written in CUDA (NVIDIA's GPU language), so Macs can't run it. I tested on Windows with a laptop RTX 4070 (8 GB), Visual Studio 2022 Build Tools 17.14, CUDA 12.8, Python 3.10 and PyTorch 2.7.1. CLoD-GS's `environment.yml` pins PyTorch 2.2.0, which has no CUDA 12.8 build, so I set up the environment by hand:

```bash
git clone --recursive https://github.com/RRfyOfficial/GazeCLoD-GS.git
cd GazeCLoD-GS
conda create -n clodgs python=3.10 -y
conda activate clodgs
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install plyfile tqdm opencv-python joblib matplotlib
```

Then build the three CUDA extensions. On Windows, do this in the "x64 Native Tools Command Prompt for VS 2022" after `set DISTUTILS_USE_SDK=1` and `set TORCH_CUDA_ARCH_LIST=8.9` (8.9 is the RTX 40 series, so change it for your GPU):

```bash
pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation submodules/fused-ssim
pip install --no-build-isolation submodules/diff-gaussian-rasterization
```

## Data

- **Scenes:** download [`tandt_db.zip`](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) and unzip it into `data/`. Truck ends up in `data/tandt/truck` and playroom in `data/db/playroom`.
- **Eye tracking:** clone the EyeNavGS [NTHU dataset](https://github.com/sawalee0811/EyeNavGS_NTHU_Dataset) into `data/eyenavgs/nthu` and, if you want it, the [Rutgers dataset](https://github.com/symmru/EyeNavGS_Rutgers_Dataset) into `data/eyenavgs/rutgers` (only used for an early cross-site check, none of the results here need it). The [EyeNavGS software](https://github.com/symmru/EyeNavGS_Software) (`data/eyenavgs/software`) is only needed if you want to see where the coordinate flip came from.

## Running it

Run everything from the repo root with the `clodgs` environment active. The examples use truck. For playroom, swap `truck` for `playroom` and `data/tandt/truck` for `data/db/playroom`.

**1. Train CLoD-GS** (about 1 hour 40 minutes per scene on my laptop). The CLoD flags are explained in the [CLoD-GS README](https://github.com/amap-cvlab/CLoD-GS#training).

```bash
python train.py -s data/tandt/truck -m output/truck_clod --eval --data_device cpu --disable_viewer --iterations 30000 --enable_opacity_decay_train --enable_decay_opacity_render --enable_distance_culling --iter_start_culling 5000 --rvd_distance_scale 5.0 --l_reg 1.0 --multi_scale_batch 2 --batch_mode accumulated --weight_scale
```

**2. Check that the gaze lines up with the splat** (optional). Writes `output/truck_clod/gaze_check/align_nthu_user10.png`.

```bash
python gazeclod/check_alignment.py -m output/truck_clod --scene truck --site nthu --user user10
```

**3. Build the heat**, once aimed by gaze and once by head (about 3 to 4 minutes each). The files go to `output/truck_clod/gaze_heat/`. Leaving out `--mode mass` gives the stamp score instead.

```bash
python gazeclod/heatmap.py -m output/truck_clod --scene truck --site nthu --mode mass
python gazeclod/heatmap.py -m output/truck_clod --scene truck --site nthu --mode mass --aim head
```

**4. Run the experiment.** The `+` adds the two heat files together. `--extra-heat` adds the gaze-only and head-only rows, `--k-sweep 2` adds $k = 2$, and the shuffled control and the oracle are on by default. Adding `--no-oracle` skips the oracle and runs faster. The second line prints the summary, and the third writes the statistics per viewer next to the CSV.

```bash
python gazeclod/eval_gaze_lod.py -m output/truck_clod --scene truck --heat output/truck_clod/gaze_heat/heat_nthu_truck_mass_sig2.5.npz+output/truck_clod/gaze_heat/heat_nthu_truck_mass_head_sig2.5.npz --main-name combo --k 4 --k-sweep 2 --extra-heat gaze=output/truck_clod/gaze_heat/heat_nthu_truck_mass_sig2.5.npz head=output/truck_clod/gaze_heat/heat_nthu_truck_mass_head_sig2.5.npz --no-live --tag main
python gazeclod/eval_gaze_lod.py -m output/truck_clod --summary output/truck_clod/gaze_lod/results_main.csv
python gazeclod/stats_people.py output/truck_clod/gaze_lod/results_main.csv
```

The how-many-people test is a separate run that builds heat from 1, 3 and 6 random people, three random picks each:

```bash
python gazeclod/eval_gaze_lod.py -m output/truck_clod --scene truck --heat output/truck_clod/gaze_heat/heat_nthu_truck_mass_sig2.5.npz+output/truck_clod/gaze_heat/heat_nthu_truck_mass_head_sig2.5.npz --main-name combo --k 4 --people 1 3 6 --s 8 16 --no-shuffled --no-live --no-oracle --tag people
```

**4b. Compare with the other ways to set the heat** (optional). On Windows, double-click `gazeclod/run_e5.bat` (photo importance, fixed foveation, live eye tracker and oracle, both scenes, about 35 to 40 minutes) and then `gazeclod/run_e6.bat` (the crowd + photo blend, about 15 to 20 minutes). Elsewhere, run the `python` lines inside them. Then the statistics and the two charts, which only need the CSVs:

```bash
python gazeclod/stats_people.py output/truck_clod/gaze_lod/results_e5.csv
python gazeclod/stats_people.py output/truck_clod/gaze_lod/results_e6.csv --pairs combo+photo_k4:combo_k4 combo+photo_k4:photo_k4
python gazeclod/plot_baselines.py --out assets/baselines
```

**5. Make the figures and the video**, using the same `--heat` value as step 4 in place of `<heat>`. The first command makes the quality-vs-budget chart and the gain table. It only needs the CSVs, so it runs without a GPU. List several CSVs for a scene with commas, and add one `--scene` per scene. Adding `--report` to this script or to `plot_baselines.py` draws smaller versions without titles, sized for a printed page.

```bash
python gazeclod/plot_results.py --scene truck=output/truck_clod/gaze_lod/results_main.csv
python gazeclod/make_examples.py -m output/truck_clod --scene truck --heat <heat> --frames even:user12:3538 odd:user19:2894
python gazeclod/make_video.py -m output/truck_clod --scene truck --heat <heat> --user user12
```

**6. Try the live viewer.** On Windows, double-click `gazeclod/run_viewer.bat`. Or:

```bash
python gazeclod/viewer.py                    # starts in truck
python gazeclod/viewer.py --scene playroom   # starts in playroom
```

The left half is plain CLoD-GS and the right half is GazeCLoD-GS, always with the same number of Gaussians. Your mouse plays the eye tracker. Hold W A S D to walk, left-drag to turn, press `[` and `]` for fewer or more Gaussians, 1 to 4 to change the right half, Z for a zoom box, R to replay a recorded viewer, T to switch scenes, P to save a screenshot and ESC to quit.

![The live viewer on truck with the zoom box on](assets/viewer_truck.jpg)

*The live viewer on truck with the zoom box on. Both halves draw about 360k Gaussians. Where the mouse points (the truck's logo), plain CLoD-GS scores 27.2 dB and GazeCLoD-GS 41.2 dB against the full-detail render.*

<details>
<summary>Playroom, and the heatmap view (key 4)</summary>

![The live viewer on playroom](assets/viewer_playroom.jpg)

![The live viewer showing the crowd heatmap](assets/viewer_heatmap.jpg)

</details>

**7. Time it at VR-like sizes** (optional, about 5 to 10 minutes). Renders one moment per viewer at 512, 1024, 1536 and 2048 pixels square and compares plain CLoD-GS with GazeCLoD-GS at the same budget and at equal quality. Close other GPU programs first.

```bash
python gazeclod/timing.py -m output/truck_clod --scene truck --heat <heat>
```

## Credits

- **CLoD-GS** by Zhigang Cheng, Mingchao Sun, Yu Liu, Zengye Ge, Luyang Tang, Mu Xu, Yangyan Li and Peng Pan ([code](https://github.com/amap-cvlab/CLoD-GS), [paper](https://arxiv.org/abs/2510.09997)). This repo started as a copy of their code. The training, the rendering and the continuous level-of-detail mechanism are theirs.
- **3D Gaussian Splatting** by Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler and George Drettakis, Inria and MPII ([code](https://github.com/graphdeco-inria/gaussian-splatting), [project page](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)). The base of CLoD-GS, including the CUDA renderer.
- **EyeNavGS** by Zihao Ding, Cheng-Tse Lee, Mufeng Zhu, Tao Guan, Yuan-Chun Sun, Cheng-Hsin Hsu and Yao Liu ([project page](https://symmru.github.io/EyeNavGS/), [paper](https://arxiv.org/abs/2506.02380)). The head and eye-tracking recordings, plus the record-and-replay viewer whose source code showed how to line their poses up with the splat.
- **Scenes:** Truck from Tanks and Temples and Playroom from Deep Blending, as packaged by the 3DGS authors.

## License

This repo keeps the [Gaussian-Splatting License](LICENSE.md) that covers the 3DGS and CLoD-GS code it is built on (non-commercial research and evaluation use). The EyeNavGS recordings and the scene datasets have their own terms, so check those before using them.

## Citation

If this is useful to you, please cite the work it builds on:

```bibtex
@inproceedings{cheng2026clodgs,
  title     = {CLoD-GS: Continuous Level-of-Detail via 3D Gaussian Splatting},
  author    = {Zhigang Cheng and Mingchao Sun and Yu Liu and Zengye Ge and Luyang Tang and Mu Xu and Yangyan Li and Peng Pan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2510.09997}
}

@article{kerbl3Dgaussians,
  author  = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  title   = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  journal = {ACM Transactions on Graphics},
  number  = {4},
  volume  = {42},
  month   = {July},
  year    = {2023},
  url     = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}

@inproceedings{ding2025eyenavgs,
  title     = {EyeNavGS: A 6-DoF Navigation Dataset and Record-n-Replay Software for Real-World 3DGS Scenes in VR},
  author    = {Zihao Ding and Cheng-Tse Lee and Mufeng Zhu and Tao Guan and Yuan-Chun Sun and Cheng-Hsin Hsu and Yao Liu},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  year      = {2025}
}
```
