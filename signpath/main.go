// signpath: classify every node of a .bnet model by the signs of its shortest paths to a target.
package main

import (
	"bufio"
	"encoding/csv"
	"flag"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

type edge struct {
	from, to string
	sign     int
}

var (
	tokRe   = regexp.MustCompile(`[A-Za-z_]\w*|\S`)
	identRe = regexp.MustCompile(`^[A-Za-z_]\w*$`)
)

func die(code int, format string, a ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", a...)
	os.Exit(code)
}

// parse reads a .bnet file into deduplicated signed edges plus the full node set.
func parse(path string) ([]edge, map[string]bool) {
	f, err := os.Open(path)
	if err != nil {
		die(1, "%v", err)
	}
	defer f.Close()
	var edges []edge
	nodes, seen := map[string]bool{}, map[edge]bool{}
	sc := bufio.NewScanner(f)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(strings.SplitN(sc.Text(), "#", 2)[0])
		tgt, expr, ok := strings.Cut(line, ",")
		tgt = strings.TrimSpace(tgt)
		if line == "" || strings.EqualFold(tgt, "targets") {
			continue
		}
		if !ok || !identRe.MatchString(tgt) {
			die(1, "line %d: expected 'Target, expression'", n)
		}
		nodes[tgt] = true
		stack, neg := []bool{false}, false // stack: negation parity of each open bracket
		for _, t := range tokRe.FindAllString(expr, -1) {
			switch {
			case t == "!":
				neg = !neg
			case t == "(":
				stack, neg = append(stack, stack[len(stack)-1] != neg), false
			case t == ")" && len(stack) > 1:
				stack = stack[:len(stack)-1]
			case t == "&" || t == "|" || t == "0" || t == "1":
				neg = false
			case identRe.MatchString(t):
				e := edge{t, tgt, 1}
				if stack[len(stack)-1] != neg {
					e.sign = -1
				}
				nodes[t], neg = true, false
				if !seen[e] {
					seen[e] = true
					edges = append(edges, e)
				}
			default:
				die(1, "line %d: unexpected %q", n, t)
			}
		}
		if len(stack) != 1 {
			die(1, "line %d: unbalanced parentheses", n)
		}
	}
	return edges, nodes
}

// paths lists every shortest path from u to target with its sign product.
func paths(u, target string, out map[string][]edge, dist map[string]int) (ps []string, signs []int) {
	if u == target {
		return []string{target}, []int{1}
	}
	for _, e := range out[u] {
		if d, ok := dist[e.to]; ok && d == dist[u]-1 {
			sub, ss := paths(e.to, target, out, dist)
			sym := map[int]string{1: "+", -1: "-"}[e.sign]
			for i := range sub {
				ps = append(ps, u+"-("+sym+")->"+sub[i])
				signs = append(signs, e.sign*ss[i])
			}
		}
	}
	return ps, signs
}

// parseList splits a comma-separated node list and checks every name exists in nodes.
func parseList(raw string, nodes map[string]bool, kind string) map[string]bool {
	set := map[string]bool{}
	for _, s := range strings.Split(raw, ",") {
		if s = strings.TrimSpace(s); s != "" {
			if !nodes[s] {
				die(2, "%s %q not found in model", kind, s)
			}
			set[s] = true
		}
	}
	return set
}

func main() {
	model := flag.String("model", "", "path to .bnet file (required)")
	target := flag.String("target", "", "target node (required)")
	source := flag.String("source", "", "comma-separated source node(s) (default: all other nodes)")
	exclude := flag.String("exclude", "", "comma-separated node(s) to exclude from paths")
	output := flag.String("output", "results.csv", "output CSV path, '-' for stdout")
	flag.Parse()
	if *model == "" || *target == "" {
		flag.Usage()
		os.Exit(2)
	}
	edges, nodes := parse(*model)
	if !nodes[*target] {
		die(2, "target %q not found in model", *target)
	}
	srcFilter := parseList(*source, nodes, "source")
	excl := parseList(*exclude, nodes, "excluded node")
	if srcFilter[*target] {
		die(2, "source %q cannot equal target", *target)
	}
	if excl[*target] {
		die(2, "cannot exclude target %q", *target)
	}
	for s := range srcFilter {
		if excl[s] {
			die(2, "cannot exclude source %q", s)
		}
	}
	out, in := map[string][]edge{}, map[string][]edge{}
	for _, e := range edges {
		out[e.from], in[e.to] = append(out[e.from], e), append(in[e.to], e)
	}
	dist := map[string]int{*target: 0} // reverse BFS from the target
	for q := []string{*target}; len(q) > 0; q = q[1:] {
		for _, e := range in[q[0]] {
			if _, ok := dist[e.from]; !ok && !excl[e.from] {
				dist[e.from] = dist[q[0]] + 1
				q = append(q, e.from)
			}
		}
	}
	var srcs []string
	for v := range nodes {
		if v != *target && !excl[v] && (len(srcFilter) == 0 || srcFilter[v]) {
			srcs = append(srcs, v)
		}
	}
	sort.Strings(srcs)
	w := os.Stdout
	if *output != "-" {
		f, err := os.Create(*output)
		if err != nil {
			die(1, "%v", err)
		}
		defer f.Close()
		w = f
	}
	cw := csv.NewWriter(w)
	cw.Write([]string{"source_node", "classification", "path_length", "net_signs", "paths"})
	for _, s := range srcs {
		d, ok := dist[s]
		if !ok {
			cw.Write([]string{s, "Unreachable", "", "", ""})
			continue
		}
		ps, signs := paths(s, *target, out, dist)
		has := map[int]bool{}
		for _, x := range signs {
			has[x] = true
		}
		cls, net := "Ambiguous", "+1;-1"
		if !has[-1] {
			cls, net = "Activator", "+1"
		} else if !has[1] {
			cls, net = "Repressor", "-1"
		}
		sort.Strings(ps)
		cw.Write([]string{s, cls, strconv.Itoa(d), net, strings.Join(ps, ";")})
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		die(1, "%v", err)
	}
}
