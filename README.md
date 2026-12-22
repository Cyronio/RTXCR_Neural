# Neural Rendering for Subsurface Scattering

This project is part of a Bachelor's thesis in Computer Science at the University of Vienna.
It aims to approximate the transmission part of a subsurface scattering solution using neural networks.
The project is based on NVIDIA's RTX Character Rendering SDK: https://github.com/NVIDIA-RTX/RTXCR. See below for build instructions and the original license.

This software contains source code provided by NVIDIA Corporation.
The NVIDIA source code is subject to the NVIDIA RTX SDK License included in License.txt.

Modifications and original code developed as part of this project are subject to their respective applicable terms and are not licensed under an open-source license that would impose additional requirements on NVIDIA's code.

You can find the thesis here: https://entertain.univie.ac.at/~hlavacs/theses/2026_Bachelor_Thesis_Miksch_Cyrill.pdf.
And you can find a presentation of this work at the Meeting C++ Student Showcase on YouTube: https://www.youtube.com/watch?v=vx19RBPdnt8.

| ![UI](./images/UI.png) |
|:--:|
| Character Renderer with Extended User Interface |

## Overview

The project involved designing suitable feature sets and integrating a data collection path into the C++/HLSL code base. Neural networks were trained with Python and PyTorch.
After training the networks, an inference path was written in HLSL. Subsequently, user interface elements were added to interactively compare the different solutions.

Two different feature sets were tested, the first with 31 input features and a second one with 19 input features, that tried to reduce redundant information. Several neural network architectures were tried and compared to one another. All networks were fully-connected feed-forward networks (multi-layered perceptrons) and used a ReLU activation function on their hidden layers.

The networks were trained on the input and output of the analytic rendering solutions that were stored in a training sample struct, copied onto buffers and written into csv files. These files then were used in Jupyter Notebook to train the different networks using PyTorch. The Python code was subsequently recreated in HLSL to inform the inference for the neural render path (see the reference images below).

| ![WeightsPython](./images/Weights_Python.png) |
|:--:|
| Weights as PyTorch tensors within Jupyter Notebook |

| ![WeightsHLSL](./images/Weights_HLSL.png) |
|:--:|
| Weights in HLSL code within the shader |

| ![NNPython](./images/NN_Python.png) |
|:--:|
| Neural Network architecture in Python using PyTorch |

| ![NNHLSL](./images/NN_HLSL.png) |
|:--:|
| Inference in HLSL inside the shader |

User Interface was extended to provide the ability to change the rendering mode on the run, between neural and analytic as well as between different network architectures.

| ![UINeural](./images/UI_Neural.png) |
|:--:|
| User Interface integration of neural rendering functionality |

## Results

For evaluation, the different network architectures have been compared against the analytic solution of the character renderer that served as ground truth. The evaluation considered rendering time, visual accuracy and visual stability. The render speed was measured in milliseconds per frame. For visual accuracy the peak signal-to-noise ratio (PSNR) was used as metric. The stability of the visuals was tested qualitatively by examining the rendered images over time for the occurrence of visual artifacts.

| ![Eval1](./images/Eval_1.png) |
|:--:|
| Test results for eight scattering samples per BSDF sample. The captions list average rendering time (mean ± standard deviation) in milliseconds per frame, the number of samples used for training and the architecture in terms of neurons per layer. Error images are shown below. |

| ![Eval2](./images/Eval_2.png) |
|:--:|
| Results showing the average rendering time (mean ± standard deviation) in milliseconds per frame in relation to the scattering sample count. Bold green indicates that the neural model is faster than the analytic solution, while light green indicates that the standard deviation ranges are overlapping. |

| ![Eval3](./images/Eval_3.png) |
|:--:|
| Results showing the average peak signal-to-noise ratio (standard deviation as error bars) of sample screenshots against an averaged reference image in dB. The reference depicts a detail with high transmission part. |

While a larger network was able to reproduce the analytic solution adequately, even on a comparably small training data set, its performance was poor, effectively running only at half the speed. A medium-sized network benefited substantially from an increase of the training data size, which resulted in a stable and faithful substitution of the analytic
solution with a 10 % reduction in rendering time. The combination of a reduced feature set, a correspondingly smaller neuron count per layer and a large training data size resulted in a good outcome as well. While its image quality proved less stable and accurate than that of the medium-sized network, it was still sufficiently accurate while reducing the rendering time by more than 20 %. Even in the case of only two scattering samples, the reduced network ran faster than the analytic solution and achieved temporary even better performance results in the case of only one scattering sample. This, while approximating the visual outcome of the renderings with a higher scattering sample count.

# RTX Character Rendering

## Introduction

RTX Character Rendering implements techniques used for rendering realistic human hair and skin.

RTX Character Rendering implements two hair shading techniques, the traditional near-field Chiang BSDF [ [Chiang15] ], and a novel far-field analytical approach developed by the Omniverse team. It also includes an optimized, high-fidelity morph target animation system for realistic hair animation. For more information on that solution and how to integrate it, please check the [RTX Character Rendering Hair Guide].

RTXCR introduces a novel hair data structure called Linear-Swept Sphere (LSS). It delivers high performance in tracing and BVH updates while maintaining exceptionally low memory consumption. Additionally, it enables SOL tracing using the LSS Hardware Intersector on 4th-generation Ray Tracing Cores in Blackwell GPUs. For other RTX GPUs, we provide a fallback solution known as Disjoint Orthogonal Triangle Strips (DOTS), which replaces traditional triangle-based strands. For more details, check our [LSS Technical Blog].

For skin, RTX Character Rendering implements a combined subsurface scattering solution which extended SOTA Burley Diffusion Profile [ [Burley15] ] with a single scattering term. This provides better support for both backward scattering from diffusion profile and forward transmission from single scattering.
For Technique Details and integration, check [RTX Character Rendering SSS Guide].

## Project structure
| Directory                                                | Details                                                |
|----------------------------------------------------------|--------------------------------------------------------|
|[/docs](docs)                                             |_Documentation for showcased tech_                      |
|[/external](external)                                     |_Helper dependencies and framework used for the samples_|
|[/assets](https://github.com/NVIDIA-RTX/RTXCR-Assets.git) |_Assets and scene definitions_                          |
|[/samples](samples/pathtracer/)                           |_Samples showcasing usage of RTX Character Rendering_   |
|[/libraries](libraries/rtxcr/)                            |_Binaries, src, includes for RTX Character Rendering_   |

### Provided samples:
- Pathtracer (default): showcases the most common use case - a pathtracer that relies on RTX Character Rendering to show the hair and skin techniques, including the hair BCSDF/BSSRDF evaluation, importance sampling and denoising (DLSS-RR/NRD).

For more details of running sample, check [RTX Character Rendering User Guide].

## Getting up and running

### Prerequisites
RTX 20 series or newer. Radeon RX 7000 Series or newer. Intel Arc Series. **|** Driver ≥ 580.88 **|** [CMake] v3.30.0 **|** [Git LFS] **|** [Vulkan SDK] 1.4.313.2 **|** Windows SDK ≥ 10.0.22621.0

### Building and Running the Sample Apps

- To get started, clone the repository along with all submodules:

    - `git clone --recursive https://github.com/NVIDIA-RTX/RTXCR.git`

    If the repository was cloned without submodules, update them separately:

    - `git submodule update --init --recursive`

There are three ways to build and run the sample. Choose the method that best suits your workflow.

#### 1. Building and Running with Scripts
If you only need to build and run the sample without modifying the code:

1. Run the `build.bat` script.
	- For AMD or Intel users, include the `-disableStreamline` parameter to disable Streamline.

2. Once the build completes successfully, execute `run.bat` to launch the application.

#### 2. Generating and Using a Visual Studio Solution
If you want to inspect or modify the code in Visual Studio:

1. Run the `generateSolution.bat` script to generate a Visual Studio solution. To automatically open the solution after generation, add the `-v` parameter.  
	- For AMD or Intel users, include the `-disableStreamline` parameter to disable Streamline.

2. We recommend selecting the `RelWithDebInfo` solution configuration and building the project in Visual Studio to achieve the best balance between performance and debugging capabilities.

3. Run the application from within Visual Studio.

#### 3. Generating a Visual Studio Solution Using CMake GUI
If you prefer configuring the solution manually:

1. Assuming that the RTXCR SDK tree is located in `D:\RTXCR`, open [CMake GUI] and set the following parameters:
	- "Where is the source code" to `D:\RTXCR`
	- "Where to build the binaries" to `D:\RTXCR\build`

2. Click "Configure", set "Generator" to the Visual Studio version you're using, set "Optional platform" to x64, click "Finish".
	- The data assets used for the sample will be automatically downloaded to the `/assets` folder in this step.
	- For AMD or Intel users, untick the "USE_VK_STREAMLINE" option in the CMake GUI to disable Streamline.

3. Click "Generate", then "Open Project".

4. We recommend selecting the `RelWithDebInfo` solution configuration and building the project in Visual Studio to achieve the best balance between performance and debugging capabilities.

5. Open the `RTXCR.sln` in the `/build` folder.

6. Build and run the application using Visual Studio.

#### 4. Run Animation (Optional)
Animation is not enabled by default. To run the animation, you can either:

1. From the command line:
   `run.bat -enableAnimation 1 -scene claire.animation.scene.json` or add `-enableAnimation 1 -scene claire.animation.scene.json`

2. From Visual Studio:
- Go to the **Debugging** tab under your project properties.
- Add the following to **Command Arguments**:
  `-enableAnimation 1 -scene claire.animation.scene.json`

## Performance

LSS reduces memory usage by up to **38%** and improves frame rate by **30%** compared to traditional PolyTube geometry.

See detailed profiling data and analysis in the [LSS (Linear Swept Spheres) Performance Analysis].

## Contact

RTXCR is actively being developed. Please report any issues directly through the GitHub issue tracker. For any information or suggestions, contact us at rtxcr-sdk-support@nvidia.com

## Citation
If you use RTXCR in a research project leading to a publication,
please cite the project.

BibTex:
```bibtex
@online{RTXCR,
   title   = {{{NVIDIA}}\textregistered{} {RTXCR}},
   author  = {{NVIDIA}},
   year    = 2025,
   url     = {https://github.com/NVIDIA-RTX/RTXCR},
   urldate = {2025-02-06},
}
```

## License
See [License.txt](License.txt)

## Reference
[1]A practical and controllable hair and fur model for production path tracing, MJY Chiang, B Bitterli, C Tappan, B Burley
Computer Graphics Forum 35 (2), 275-283 | [Paper Link](https://benedikt-bitterli.me/pchfm/)

[2]Approximate Reflectance Profiles for Efficient Subsurface Scattering. Per H. Christensen, B Burley.“An approximate reflectance profile for efficient subsurface scattering.” ACM SIGGRAPH (2015): 1-1 | [Paper Link](https://graphics.pixar.com/library/ApproxBSSRDF/paper.pdf)


[RTX Character Rendering Hair Guide]: docs/RtxcrHairGuide.md
[LSS Technical Blog]: https://developer.nvidia.com/blog/render-path-traced-hair-in-real-time-with-nvidia-geforce-rtx-50-series-gpus/
[RTX Character Rendering SSS Guide]: docs/RtxcrSssGuide.md
[RTX Character Rendering User Guide]: docs/RtxcrUserGuide.md
[LSS (Linear Swept Spheres) Performance Analysis]: docs/RtxcrLssPerf.md
[Chiang15]: https://benedikt-bitterli.me/pchfm/
[Burley15]: https://graphics.pixar.com/library/ApproxBSSRDF/paper.pdf
[CMake]: https://cmake.org/download/
[Git LFS]: https://git-lfs.com/
[Vulkan SDK]: https://vulkan.lunarg.com/sdk/home#windows
[CMake GUI]: https://cmake.org/download/
