"""Verify raw exchange and every per-axis K/V tile address for the three cases."""
assert sorted(15*r+c if c!=15 else 240+r for r in range(16) for c in range(16))==list(range(256))
for c in range(16):
    for k in (0,8):
        assert len({(15*r+c if c!=15 else 240+r)%8 for r in range(k,k+8)})==8
# Stage order K[h,r,key,c] / V[h,c/8,r,c%8,key], every 16-byte chunk.
for n in [800,1000,1200]:
    T=(n+63)//64
    RT=(n//4)*T
    seen=bytearray(RT*4*128)
    for wg in range(n//4):
        for j in range(4*T):
            z=wg*T+j//4
            s=j%4
            for h in range(4):
                base=(h*RT+z)*128
                for r in range(4):
                    a=base+16*r+4*s
                    assert a==(h*RT*16384+512*(s+4*(8*z+r)))//128
                    assert not any(seen[a:a+4])
                    seen[a:a+4]=b'1111'
                    for k in range(4):
                        a=base+64+16*k+4*r+s
                        assert a==(h*RT*16384+128*(s+4*(32*z+16+4*k+r)))//128
                        assert not seen[a]
                        seen[a]=1
    assert 0 not in seen
    print(n, len(seen)*128, "bytes per KV axis, full coverage and no collisions")
