from dataclasses import replace
import os
import subprocess
import numpy as np
from train_vsm import VSMInputs, decode

base = VSMInputs(.8, 2.59, 1., 15, 0., 20., .2)
cases = [base, replace(base,load_error=.01), replace(base,fault_g=16.), replace(base,duration_s=.16)]
result = subprocess.run([os.environ.get('VSM_JULIA','julia'),'--project=model',
                         '-t','4','vsm_rollout.jl'],input=';'.join(c.request() for c in cases)+'\n',
                        text=True, capture_output=True,check=True)
lines=result.stdout.splitlines()
assert len(lines)==4
runs=[decode(line,c) for line,c in zip(lines,cases)]
for times,s in runs:
    print(times, s[0,22],s[1,22])
    np.testing.assert_array_equal(s[0],runs[0][1][0])
for _,s in runs[1:]:
    assert not np.allclose(s[2,:20],runs[0][1][2,:20])
assert np.isinf(runs[0][0][1]) and np.isfinite(runs[1][0][1])
