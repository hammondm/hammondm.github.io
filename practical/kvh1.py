from pyfoma import FST

f = open('kortho.txt','r')
t = f.read()
f.close()

lines = t.split('\n')[:-1]

conie = FST.re("~(.* [ie] [^ieIaUOuo]* [IaUOuo] .*)")
conIa = FST.re("~(.* [Ia] [^ieIaUOuo]* [ieUOuo] .*)")
conUO = FST.re("~(.* [UO] [^ieIaUOuo]* [ieIauo] .*)")

conu = FST.re("~(.* u [^ieIaUOuo]* [ieIUO] .*)")
cono = FST.re("~(.* o [^ieIaUOuo]* [ieIaUO] .*)")

stem = FST.re(
	"$ie & $Ia & $UO & $u & $o",
	{'ie':conie,'Ia':conIa,'UO':conUO,
	'u':conu,'o':cono}
)

stems = set()
for line in lines:
	bits = line.split('\t')
	wrds = bits[0].split(' ')
	stems.add(wrds[-1])

for item in stems:
	res = list(stem.generate(item[:-2]))
	if len(res) != 1:
		print(item)

