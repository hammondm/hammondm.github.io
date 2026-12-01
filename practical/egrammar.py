import re
from pyfoma import FST

f = open('uni/est.txt','r')
t = f.read()
f.close()
lines = t.split('\n')
lines = [line for line in lines if len(line) > 0]

tagseqs = set()

for line in lines:
	if re.search("\tN;",line):
		bits = line.split('\t')
		tagseqs.add(bits[2])

case = FST.re(
	"'ACC'|'COM'|'PRT'|'IN+ESS'|'TERM'|'AT+ALL'|'AT+ABL'|" +
	"'GEN'|'NOM'|'FRML'|'PRIV'|'AT+ESS'|'IN+ABL'|'TRANS'|" +
	"'IN+ALL'"
)

tag = FST.re(
	"N;$c;('SG'|'PL')",
	{'c':case}
)

res = list(tag.words())

generated = set()
for r in res:
	nt = ''.join([x[0] for x in r[1]])
	generated.add(nt)

print(generated == tagseqs)

