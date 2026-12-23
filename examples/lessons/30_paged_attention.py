"""第 30 课 · 图解 PagedAttention 与 KV Cache 分页"""

from collections import Counter
tables = {"A":[5,1,7], "B":[5,3]}
refs = Counter(p for row in tables.values() for p in row)
def slot(key,t,size=4):
    page,offset = divmod(t,size)
    return tables[key][page]*size+offset
assert slot("A",8)==28 and slot("A",0)==slot("B",0)
print(len(refs),refs)
released = []
for p in tables.pop("A"):
    refs[p] -= 1
    if refs[p]==0:
        released.append(p)
assert released == [1,7] and refs[5] == 1
print(released, slot("B",4))
