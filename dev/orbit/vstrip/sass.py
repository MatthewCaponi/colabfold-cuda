import re
from collections import Counter
print('mode,last,expf,bt,qgmma,bar_sync,depbar,arrive,ldl,stl')
for f in open('reader.sass').read().split('Function : ')[1:]:
    m = re.match(r'.*?(streamRows8_4x4K|stripK|brokenK)ILi(\d+)ELb1ELi(\d+)ELb\dELb1ELb1ELb(\d)E',f.splitlines()[0])
    if m:
        print(*m.groups(),*(f.count(t) for t in ['QGMMA.','BAR.SYNC','DEPBAR','WARPGROUP.ARRIVE',' LDL',' STL']),sep=',')
