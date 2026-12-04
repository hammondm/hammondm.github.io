from pyfoma import FST

f = open('kir_cyrl_broad.tsv','r')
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

table = str.maketrans(
   "жиүыcэoбрмсчyяушpпаeгкөңлнзйтд",
   "ZiUIsEobrmsCuAuSrpaegkONlnzjtd"
)

for line in lines:
	bits = line.split('\t')
	word = bits[0].lower().translate(table)
	res = list(stem.generate(word))
	if len(res) != 1:
		print(f'{line}:\t{word}')

