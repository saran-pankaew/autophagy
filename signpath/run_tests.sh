#!/bin/bash
# Runs signpath on hand-built networks and diffs against hand-derived expected CSVs.
cd "$(dirname "$0")" && go build -o signpath . || exit 1
fail=0
check() { # name target
  if ./signpath -model "testdata/$1.bnet" -target "$2" -output - | diff - "testdata/$1.expected.csv"; then
    echo "PASS $1"; else echo "FAIL $1"; fail=1; fi
}
expect_exit() { # code description args...
  local want=$1 what=$2; shift 2
  ./signpath "$@" -output /dev/null 2>/dev/null
  if [ $? -eq "$want" ]; then echo "PASS $what"; else echo "FAIL $what"; fail=1; fi
}
check toy T
check chain N5
check parity T
printf 'A, B ^ C\n' > /tmp/signpath_bad.bnet
printf 'A, (B\n' > /tmp/signpath_paren.bnet
printf 'N1, N1\r\nN2, !N1\r\n' > /tmp/signpath_crlf.bnet
expect_exit 2 "unknown target"  -model testdata/toy.bnet -target NOPE
expect_exit 2 "unknown source"  -model testdata/toy.bnet -target T -source NOPE
expect_exit 2 "unknown exclude" -model testdata/toy.bnet -target T -exclude NOPE
expect_exit 2 "source==target"  -model testdata/toy.bnet -target T -source T
expect_exit 2 "exclude target"  -model testdata/toy.bnet -target T -exclude T
expect_exit 2 "exclude source"  -model testdata/toy.bnet -target T -source A -exclude A
expect_exit 2 "missing flags"   -model testdata/toy.bnet
expect_exit 1 "illegal char"    -model /tmp/signpath_bad.bnet -target A
expect_exit 1 "unbalanced paren" -model /tmp/signpath_paren.bnet -target A
expect_exit 1 "missing file"    -model nope.bnet -target A
if [ "$(./signpath -model /tmp/signpath_crlf.bnet -target N2 -output - | tail -1)" = "N1,Repressor,1,-1,N1-(-)->N2" ]; then
  echo "PASS crlf"; else echo "FAIL crlf"; fail=1; fi
if [ "$(./signpath -model testdata/toy.bnet -source A -target T -exclude C -output - | tail -1)" = "A,Activator,3,+1,A-(+)->B-(+)->D-(+)->T" ]; then
  echo "PASS source+exclude"; else echo "FAIL source+exclude"; fail=1; fi
if [ "$(./signpath -model testdata/toy.bnet -source A -target T -exclude B,C -output - | tail -1)" = "A,Unreachable,,," ]; then
  echo "PASS exclude-all-routes"; else echo "FAIL exclude-all-routes"; fail=1; fi
exit $fail
