# `signpath` — code walkthrough

`signpath` reads a `.bnet` model and a target node. For each other node it finds every shortest path to the target, multiplies the edge signs along each path, and labels the node `Activator`, `Repressor`, `Ambiguous`, or `Unreachable`.

- **Code:** one file, [main.go](main.go): 170 lines, 160 of them code. Standard library only.
- **Run it:**
  ```bash
  cd tools/signpath && go build -o signpath .
  ./signpath -model ../../model/autophagy_september26/Autophagy_and_apoptosis_Sept26.bnet -target Apoptosis -output out.csv
  bash run_tests.sh   # builds the tool and runs every test
  ```

## The big picture
```
.bnet file ──parse()──► signed edges + node set
                           │
                build out[] / in[] adjacency
                           │
      reverse BFS from target ──► dist[u] = shortest distance from u to the target
                           │
  for each source: paths() walks only the edges that step dist down by 1
                           │
       collect path signs ──► Activator / Repressor / Ambiguous / Unreachable ──► CSV
```

---

## Line by line

### Header and types (L1–29)
| Lines | What it does |
|---|---|
| [1–14](main.go#L1-L14) | Package `main` and the standard-library imports. |
| [16–19](main.go#L16-L19) | `edge{from, to, sign}`. All three fields are comparable, so an `edge` can be a map key. Deduplication relies on this. |
| [22](main.go#L22) | `tokRe` is the tokenizer: one identifier (`[A-Za-z_]\w*`), **or** any single non-space character. Operators, brackets, `0`/`1`, and illegal characters like `^` each become a one-character token. Whitespace disappears automatically. |
| [23](main.go#L23) | `identRe` checks whether a whole string is a valid node name. |
| [26–29](main.go#L26-L29) | `die` prints to stderr and exits with the given code. It replaces all error plumbing. |

### `parse` — `.bnet` → signed edges (L31–82)
| Lines | What it does |
|---|---|
| [33–37](main.go#L33-L37) | Open the file; exit 1 if it is missing. |
| [38–39](main.go#L38-L39) | `edges` holds the result list. `nodes` is the node set. `seen` makes sure each `(from,to,sign)` edge is stored only once. |
| [41](main.go#L41) | Read line by line, with `n` as the line number for error messages. |
| [42](main.go#L42) | Drop everything after `#`, then trim. `TrimSpace` also removes `\r`, so CRLF files work. |
| [43–44](main.go#L43-L44) | Split on the **first** comma into the target and the expression. |
| [45–47](main.go#L45-L47) | Skip blank lines and the BoolNet header `targets, factors`. |
| [48–50](main.go#L48-L50) | No comma, or a bad target name → exit 1 with the line number. |
| [51](main.go#L51) | The rule's target is a node, even if its rule is a constant (`K, 1`). |
| [52](main.go#L52) | **Sign tracking.** `stack` holds the negation parity of each open bracket level (the bottom entry is `false` = positive). `neg` records whether a `!` is waiting to apply to the next item. |
| [55–56](main.go#L55-L56) | `!` flips the pending negation, so `!!A` cancels out. |
| [57–58](main.go#L57-L58) | `(` pushes `parent parity XOR pending !`, so `!(` negates everything inside the bracket. Then the pending `!` is cleared. |
| [59–60](main.go#L59-L60) | `)` pops a level. The `len(stack) > 1` guard means an extra `)` falls through to the error case (`default`). |
| [61–62](main.go#L61-L62) | `&`, `|`, `0`, `1` produce no edge. Constants are simply ignored. |
| [63–67](main.go#L63-L67) | An identifier becomes an edge `regulator → target`. Its sign is `-1` when `bracket parity XOR pending !` is true. |
| [68](main.go#L68) | Every regulator is a node, including inputs that have no rule of their own. Then the pending `!` is cleared. |
| [69–72](main.go#L69-L72) | Store the edge only the first time it is seen. `A&B \| A&C` gives one `A→X(+)` edge, not two. A regulator that appears with both signs gives two edges. |
| [73–74](main.go#L73-L74) | Any other token (`^`, `~`, …) → exit 1 with the line number. |
| [77–79](main.go#L77-L79) | At the end of the line every bracket must be closed. |

**Example:** how `T, !(A | !B)` is tokenized.
| token | `neg` | `stack` | edge |
|---|---|---|---|
| `!` | true | [F] | |
| `(` | false | [F, **T**] | |
| `A` | false | [F, T] | parity T≠F → **A −1** |
| `\|` | false | [F, T] | |
| `!` | true | [F, T] | |
| `B` | false | [F, T] | parity T≠T → **B +1** |
| `)` | false | [F] | |

### `paths` — enumerate shortest paths (L84–100)
| Lines | What it does |
|---|---|
| [85](main.go#L85) | Returns two parallel lists: path strings and their sign products. |
| [86–88](main.go#L86-L88) | Base case: at the target there is one path, `"T"`, with sign `+1` (the neutral value for multiplication). |
| [89–90](main.go#L89-L90) | Follow only the out-edges that bring the walk exactly one step closer (`dist[v] = dist[u]−1`). Those edges form the shortest-path DAG, so every path found is a shortest path. There are no cycles, so no visited set is needed. |
| [91](main.go#L91) | Recurse to get every shortest path from the next node. |
| [92](main.go#L92) | Turn the sign into a `+` or `-` label for the arrow. |
| [93–96](main.go#L93-L96) | Prepend `u-(±)->` to each sub-path and multiply its sign by this edge's sign. |

Runtime is proportional to the number of shortest paths found (times their length), as the spec requires.

### `main` — wiring and output (L102–170)
| Lines | What it does |
|---|---|
| [103–110](main.go#L103-L110) | The three flags. A missing `-model` or `-target` → usage message, exit 2. |
| [111–114](main.go#L111-L114) | Parse the model. A target not in the model → exit 2. |
| [115–118](main.go#L115-L118) | Build the forward (`out`) and reverse (`in`) adjacency lists from the edge list. |
| [119–127](main.go#L119-L127) | **Reverse BFS.** Starting at the target, walk the edges backwards. The first time a node is reached gives its shortest distance. The slice `q` is the queue (`q[1:]` pops). O(V+E). |
| [128–134](main.go#L128-L134) | Sources = every node except the target, sorted so the output is deterministic. |
| [135–143](main.go#L135-L143) | Write to stdout if `-output -`, otherwise create the file. |
| [145](main.go#L145) | The CSV header. |
| [147–151](main.go#L147-L151) | No `dist` entry means no directed path → `Unreachable`, with the remaining columns empty. |
| [152–156](main.go#L152-L156) | Enumerate the paths and collect which signs occur. |
| [157–162](main.go#L157-L162) | Classify: start from `Ambiguous`, then narrow to `Activator` if there is no `-1` path, or `Repressor` if there is no `+1` path. |
| [163–164](main.go#L163-L164) | Sort the paths and write the row. |
| [166–169](main.go#L166-L169) | Flush the CSV and report any write error. |

---

## Tests ([run_tests.sh](run_tests.sh))
The script builds the tool, diffs its output against hand-derived CSVs in `testdata/`, and checks exit codes. **All 9 checks pass.**

| Network | Target | What it checks | Expected result |
|---|---|---|---|
| [toy.bnet](testdata/toy.bnet) | `T` | header, comments, `B&C\|B` dedup, `& 1` constant, `K, 1` constant rule, `Y&!Y` multigraph, `!(T&!K)` bracket negation, unreachable nodes | `A` Ambiguous len 3 (via `B` +, via `C` −) · `B`,`C`,`D`,`X` Activator · `Y` Ambiguous len 2 (two paths on the same nodes, opposite signs) · `K`,`Z` Unreachable |
| [chain.bnet](testdata/chain.bnet) | `N5` | known path lengths 1–4 with alternating signs | `N4` Act 1 · `N3` Rep 2 · `N2` Rep 3 · `N1` Act 4 (− + − + = +) |
| [parity.bnet](testdata/parity.bnet) | `T` | `!(A\|!B)`, `!!C`, implicit inputs, a longer path that must be ignored | `A` Rep 1 (the length-3 path `A→D→B→T` is not listed) · `B`,`C` Act 1 · `D` Act 2 |
| inline files | — | unknown target → 2, missing flag → 2, `^` → 1, `(B` → 1, missing file → 1, CRLF input parses | all as listed |

## Result on the real model
`Autophagy_and_apoptosis_Sept26.bnet`, target `Apoptosis`:

- **Rows:** 118 sources, i.e. 119 nodes in the model.
- **Classes:** 9 Activator · 10 Repressor · **89 Ambiguous** · 10 Unreachable.
- **Sanity check:** `Caspase_3_6_7_C` is `Activator` with length 1 (it is the only regulator of `Apoptosis`).
- **Most paths:** `AA_Starvation`, with 60 shortest paths.

> [!NOTE]
> Most nodes come out Ambiguous for a structural reason. A few hub rules use the same regulator with both signs, e.g. `Caspase9_APAF1_C` is both `+` and `−` on `Caspase_3_6_7_C`. Every path through such an edge splits into a `+` copy and a `−` copy, so nearly everything upstream of it becomes Ambiguous. Signs here are purely syntactic (by design).
