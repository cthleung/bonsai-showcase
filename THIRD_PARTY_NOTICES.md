# Third-party notices

`capture/chatgpt_parse.py` includes code ported from [pavel-voronin/chatgpt-sync](https://github.com/pavel-voronin/chatgpt-sync): walking a conversation from `current_node` back to the root, and deciding which nodes are hidden. That code is used under the MIT License:

```
MIT License

Copyright (c) 2026 Pavel Voronin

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

## Chrome history source

`ingest/sources/chrome_history/` follows the way these projects read Chrome's History file. It reads the same tables and numbers and copies none of their code. The credit lines are also in `visits.py` and `visit_item.py`.

- [browserexport](https://github.com/purarue/browserexport) (MIT License): the join of `visits` to `urls` and the 1601 epoch offset.
- [plaso](https://github.com/log2timeline/plaso) (Apache-2.0 License): the core mask of a page transition and reading the `visit_source` table.
- Chromium (BSD-3-Clause License): the transition types and qualifiers in `ui/base/page_transition_types.h`, and the duration and annotation columns, checked against `components/history/core/browser/`.
