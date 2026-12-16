# Third-party notices

Code in this repository that comes from, or is adapted from, other projects. Everything else is under the MIT licence in `LICENSE`.

| where | from | licence |
|---|---|---|
| parts of `pipeline/lexeme_aligner/eval/llm_prompt.py` (the whole-verse contract, the packed-call wrapper) | [openbibleinfo/American-Standard-Version-Bible-Alignment-Data](https://github.com/openbibleinfo/American-Standard-Version-Bible-Alignment-Data) | MIT, text below |
| `pipeline/split_engine/` | bcv-commons/make-tanakh | MIT, `pipeline/split_engine/LICENSE` |
| `pipeline/vendor/bibles/` | bcv-commons/bibles | CC0 1.0, `pipeline/vendor/bibles/LICENSE` |

Data files keep their own licences; see `config/PROVENANCE.txt`.

[eflomal](https://github.com/robertostling/eflomal) (GPL-3.0) is not part of this repository. The user installs it, and our code runs its
command `eflomal-align` as a separate program.

## openbibleinfo/American-Standard-Version-Bible-Alignment-Data (its code)

```
MIT License

Copyright (c) 2026 OpenBible.info contributors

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
