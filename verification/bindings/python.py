import json
import sys
from lexcount import Counter

try:
    with Counter(sys.argv[1], cache=sys.argv[2]) as counter:
        print(json.dumps(counter.count(json.loads(sys.argv[3]))))
except ValueError as exc:
    print(str(exc), file=sys.stderr)
    sys.exit(42)
