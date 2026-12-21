# Kan vi byta frässkär senare utan fler haverier?

*Sammanfattning på en sida för produktionstekniker, NC-programmerare och chefer*

## Problemet
Idag byts skär oftast efter ett fast antal detaljer. Det antalet måste skydda mot det skär som slits snabbast, så de
flesta skär kasseras med användbar livslängd kvar.

## Vad jag gjorde
Jag använde ett öppet dataset med 15 planfräsningsskär i gjutjärn och stål, där varje skär körts från nytt tills det var
utslitet. Spindelström, vibrationer och akustisk emission registrerades, och fasförslitningen mättes i mikroskop. Jag byggde
en modell som skattar förslitningen och testade den alltid på ett skär som modellen aldrig hade sett. Sedan simulerade jag
tre sätt att bestämma när skäret ska bytas.

## Resultat

| Regel för skärbyte | Utnyttjad livslängd | Skär över förslitningsgränsen 0,3 mm |
|---|---|---|
| Fast livslängd (dagens arbetssätt) | 44 % | 0 av 15 |
| Förslitningsmodell med skärtid och skärdata | **66 %** | 0 av 15 |
| Förslitningsmodell som även använder spindelström och akustisk emission | 54 % | 0 av 15 |

1. **Den största vinsten kräver ingen ny hårdvara.** När skärdata för varje operation vägs in, i stället för en enda
   försiktig livslängd, utnyttjades 22 procentenheter mer av varje skär, utan fler haverier.
2. **Spindelströmmen är den användbara sensorn.** Den finns redan tillgänglig från spindeldriften. Vibrationsgivare tillförde inget.
3. **Sensorerna gör förslitningsskattningen cirka 10 % noggrannare**, men 15 skär räcker inte för att visa att de ger säkrare beslut.
4. **Kontrollera data innan du litar på dem.** Två mätningar var korrupta, och spindelströmmens kanal mättades vid de tyngsta
   skären. I en fabrik är det en inställning av sensorns mätområde som ska åtgärdas, inte ett modelleringsproblem.

## Vad jag skulle göra på en riktig linje
1. Logga spindelström per detalj från driften och koppla den till loggen över skärbyten.
2. Kör modellen i *skuggläge*. Den ger bara råd, och den befintliga räknaren bestämmer, tills några hundra skär har följts.
3. Inför först livslängd som tar hänsyn till skärdata. Lägg sedan till sensormodellen som tidig varning för skär som slits
   onormalt snabbt.
4. Följ upp antal skär per 1000 detaljer samt kassation och omarbete orsakade av verktygsförslitning.

*Begränsningar: en maskin, 15 skär, skärdata från laboratorieförsök. Procentsatserna visar en riktning och behöver bekräftas
med produktionsdata.*
