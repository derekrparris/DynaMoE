# Third-Party Licenses and Acknowledgements

DynaMoE incorporates, links with, or is inspired by several open-source libraries, frameworks, and research projects. This document lists these third-party components along with their respective licenses and copyright notices.

---

## Table of Contents

1. [Rust Dependencies](#rust-dependencies)
   - [safetensors](#safetensors)
   - [tokenizers](#tokenizers)
   - [memmap2](#memmap2)
   - [serde & serde_json](#serde--serde_json)
   - [uniffi-rs](#uniffi-rs)
   - [libc](#libc)
2. [Architectural Inspirations & Open-Source Projects](#architectural-inspirations--open-source-projects)
   - [Chromium & Google Chrome Headless Browser Automation](#chromium--google-chrome-headless-browser-automation)
   - [JetSpec](#jetspec)
   - [Flash-MoE](#flash-moe)
   - [Colibri](#colibri)
3. [Swift Package Dependencies](#swift-package-dependencies)
   - [Sparkle](#sparkle)
   - [Hummingbird](#hummingbird)
   - [ServiceLifecycle](#servicelifecycle)
   - [Transitive Swift Package Dependencies](#transitive-swift-package-dependencies)
4. [Apple Frameworks & Swift Standard Library](#apple-frameworks--swift-standard-library)

---

## Rust Dependencies

The entries below are the crates `core/Cargo.toml` names directly. Every one of them is statically
linked into the app along with its own dependencies, and the full resolved graph (162 packages at the
time of writing) is pinned in the tracked `core/Cargo.lock`; this section attributes the direct
dependencies rather than reproducing that lock file.

### safetensors
* **Repository:** https://github.com/huggingface/safetensors
* **Copyright:** Copyright (c) HuggingFace Inc.
* **License:** Apache License 2.0

```text
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

### tokenizers
* **Repository:** https://github.com/huggingface/tokenizers
* **Copyright:** Copyright (c) HuggingFace Inc.
* **License:** Apache License 2.0

```text
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

### memmap2
* **Repository:** https://github.com/RazrFalcon/memmap2-rs
* **Copyright:** 
  - Copyright (c) 2020 Yevhenii Reizner
  - Copyright (c) 2015 Dan Burkert
* **License:** MIT License / Apache License 2.0

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

### serde & serde_json
* **Repository:** https://github.com/serde-rs/serde (serde), https://github.com/serde-rs/json (serde_json)
* **Copyright:** Copyright (c) 2014-2024 Erick Tryzelaar and David Tolnay
* **License:** MIT License / Apache License 2.0

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

### uniffi-rs
* **Repository:** https://github.com/mozilla/uniffi-rs
* **Copyright:** Copyright (c) Mozilla Foundation
* **License:** Mozilla Public License 2.0 (MPL-2.0)

```text
This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this
file, You can obtain one at http://mozilla.org/MPL/2.0/.
```

---

### libc
* **Repository:** https://github.com/rust-lang/libc
* **Copyright:** Copyright (c) 2014-2024 The Rust Project Developers
* **License:** MIT License / Apache License 2.0

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Architectural Inspirations & Open-Source Projects

### Chromium & Google Chrome Headless Browser Automation
* **Project:** Chromium Open Source Project / Google Chrome
* **Repository:** https://chromium.googlesource.com/chromium/src
* **Copyright:** Copyright (c) 2008-2026 The Chromium Authors & Google LLC. All rights reserved.
* **License:** BSD 3-Clause License / Apache License 2.0
* **Description:** DynaMoE orchestrates local sandboxed headless Chromium and Google Chrome browser instances (`--headless=new --dump-dom`) on macOS to deliver real-time, privacy-preserving web search and JavaScript Single-Page Application (SPA) DOM extraction without third-party tracking or cloud search API keys.

```text
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
   * Neither the name of Google LLC nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

### JetSpec
* **Paper / Research:** *JetSpec: Accelerating LLM Decoding via Parallel Tree Drafting and Verification* (Hao AI Lab / UC San Diego — [arXiv:2606.18394](https://arxiv.org/html/2606.18394v2))
* **Description:** Speculative decoding architecture utilizing parallel causal draft heads and tree-causal attention masking for multi-token acceptance per forward step.

---

### Flash-MoE
* **Repository:** https://github.com/danveloper/flash-moe
* **Author:** Dan Woods
* **License:** Apache License 2.0
* **Description:** Pioneered contiguous binary layer repackaging (`packed_experts/layer_XX.bin`) for high-throughput asynchronous POSIX file streaming directly into shared Metal GPU buffers.

```text
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

### Colibri
* **Repository:** https://github.com/JustVugg/colibri
* **Author:** JustVugg
* **License:** MIT License / Apache License 2.0
* **Description:** Pioneering exploration of off-disk model weight execution and memory-mapped inference.

---

## Swift Package Dependencies

DynaMoE's Xcode targets reference three Swift packages directly -- Sparkle, Hummingbird and ServiceLifecycle -- and Hummingbird's own graph brings in the rest. The exact resolved graph is pinned in [`Package.resolved`](DynaMoE/DynaMoE.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved).

### Sparkle
* **Repository:** https://github.com/sparkle-project/Sparkle
* **Copyright:** Copyright (c) 2006-2013 Andy Matuschak; Copyright (c) 2009-2013 Elgato Systems GmbH; Copyright (c) 2011-2014 Kornel Lesiński; Copyright (c) 2015-2017 Mayur Pawashe; Copyright (c) 2014 C.W. Betts; Copyright (c) 2014 Petroules Corporation; Copyright (c) 2014 Big Nerd Ranch. All rights reserved.
* **License:** MIT License (the package's own `LICENSE` file also carries external licenses for bundled code, such as bsdiff)

```text
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

---

### Hummingbird
* **Repository:** https://github.com/hummingbird-project/hummingbird
* **Copyright:** the Hummingbird project contributors (see the package's `CONTRIBUTORS.txt`)
* **License:** Apache License 2.0

```text
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

### ServiceLifecycle
* **Repository:** https://github.com/swift-server/swift-service-lifecycle
* **Copyright:** the Swift Service Lifecycle project contributors
* **License:** Apache License 2.0 (the license text under Hummingbird above applies)

---

### Transitive Swift Package Dependencies

Hummingbird resolves the SwiftNIO server ecosystem plus the HTTP, crypto, collections, configuration, logging and metrics packages it builds on. Each ships its own `LICENSE` file in the SwiftPM checkout and is licensed under the Apache License 2.0:

`async-http-client`, `swift-algorithms`, `swift-asn1`, `swift-async-algorithms`, `swift-atomics`, `swift-certificates`, `swift-collections`, `swift-configuration`, `swift-crypto`, `swift-distributed-tracing`, `swift-http-structured-headers`, `swift-http-types`, `swift-log`, `swift-metrics`, `swift-nio`, `swift-nio-extras`, `swift-nio-http2`, `swift-nio-ssl`, `swift-nio-transport-services`, `swift-numerics`, `swift-service-context`, `swift-system`.

---

## Apple Frameworks & Swift Standard Library

DynaMoE is built with the Apple Swift programming language and utilizes Apple system frameworks:
* **Metal, MetalKit & Metal Performance Shaders (MPS):** Provided under the Apple SDK and macOS Developer License Agreements.
* **Apple Accelerate (`vDSP`, `vecLib`):** Hardware-vectorized signal processing and linear algebra routines provided under macOS SDK terms.
* **Swift Standard Library:** Licensed under the Apache License 2.0 with Runtime Library Exception.
