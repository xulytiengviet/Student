"""Core symbol IDs only; byte fallback and special tokens are outside this mapping."""
ALPHABET = "abcdefghijklmnopqrstuvwxyz "
def to_trits(i):
    if not isinstance(i,int) or not 0 <= i < 27: raise ValueError("core ID only")
    return (i//9-1,i//3%3-1,i%3-1)
def from_trits(t):
    if len(t)!=3 or any(x not in (-1,0,1) for x in t): raise ValueError("three balanced trits required")
    return 9*(t[0]+1)+3*(t[1]+1)+(t[2]+1)
if __name__=="__main__":
    assert all(from_trits(to_trits(i))==i for i in range(27))
