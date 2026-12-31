# Ordered scan versus frozen lanes

Negative changes favor ordered scan. Bold marks regressions over 5%. Panel medians weight each input equally and exclude the full runs.

| Group | Inputs | Cycles % | Instructions % | Time % | Both counters lower |
|---|---:|---:|---:|---:|---:|
|panel|32|-1.46|-7.66|-0.74|20|
|heldout|29|-4.12|-7.68|-4.04|23|
|third|21|-3.08|-7.43|-1.80|18|
|large|10|-1.39|-5.02|-2.52|9|
|scale|7|-7.52|-9.48|-6.76|7|
|equal|5|-1.60|-8.76|-1.74|3|
|stress|2|-3.96|-7.67|-2.92|1|
|inverse|6|-2.35|-8.29|-2.27|5|
|g-shifted|6|-16.11|-20.91|-19.07|6|
|traps|3|-6.24|-12.59|-4.80|3|
|All panels|121|-2.84|-7.86|-2.47|95|

| Group | Input | Visits before | Visits after | Cycles % | Instructions % | Time % | Flags |
|---|---|---:|---:|---:|---:|---:|---|
|full|full|1665949868|1305216009|-13.46|-21.23|-13.14||
|serial|full|1665949868|1305216009|-13.33|-21.23|-13.46||
|panel|aftershocks|41184|12464|-2.20|-7.33|+3.62|time vs cycles|
|panel|amr|18441269|9098581|-13.01|-14.07|-7.46||
|panel|bacterial-DNA|28247|7456|+1.53|-7.46|-1.21|time vs cycles, cycles vs instructions, core mix|
|panel|birdsong|465028|194812|-5.82|-7.62|+2.69|time vs cycles|
|panel|chembl|889782|293402|-1.50|-8.09|-1.19||
|panel|code-languages|785123|352857|-3.66|-8.17|+0.39|time vs cycles|
|panel|code-projects|374266|143460|-3.52|-8.00|-6.54||
|panel|digits|538723|210369|+2.62|-6.58|-2.93|time vs cycles, cycles vs instructions|
|panel|earthquakes|1162324|557410|+1.92|-7.98|+1.29|cycles vs instructions|
|panel|heart-rhythm|675630|293379|-0.60|-7.99|+0.06|time vs cycles, core mix|
|panel|heartbeats|408444|132362|+0.22|-7.55|+4.45|cycles vs instructions|
|panel|hiv|466122|154560|+1.31|-7.56|-9.88|time vs cycles, cycles vs instructions|
|panel|human-DNA|36956|9932|-4.06|-7.71|-3.12|core mix|
|panel|meetings|12067067|6038915|-5.58|-12.67|-4.17||
|panel|music|41609|12630|+0.37|-7.14|**+7.49**|cycles vs instructions, core mix|
|panel|overlapped-voices|4378000|2279517|-6.34|-11.11|-3.48||
|panel|pacific|766817|278411|**+6.35**|-5.46|+1.52|cycles vs instructions|
|panel|patches|2368485|934692|+2.49|-6.74|+0.90|cycles vs instructions, core mix|
|panel|phone-motion|1705572|804258|-2.37|-8.74|-11.82||
|panel|plays|2703534|1314294|-5.47|-9.49|-3.83||
|panel|pubmed|116162|17549|**+5.00**|-5.32|-2.47|time vs cycles, cycles vs instructions|
|panel|questions|386651|117641|+3.45|-4.85|-0.86|time vs cycles, cycles vs instructions|
|panel|server-logs|16095801|8064052|-17.76|-15.86|-18.11||
|panel|sleep|717603|319276|-1.43|-7.90|+2.58|time vs cycles|
|panel|soundscapes|3185561|1516742|-4.75|-10.49|**+6.49**|time vs cycles|
|panel|states|686776|248491|-0.97|-5.62|+2.65|time vs cycles|
|panel|station|3808103|1671057|-1.54|-7.03|-0.70||
|panel|swissprot|1872086|791368|-1.37|-6.83|-0.78||
|panel|trembl|1567882|608331|+0.33|-6.36|+3.67|cycles vs instructions|
|panel|two-voices|4834126|2527747|-8.01|-11.13|-0.14||
|panel|video|246660|100789|+1.34|-7.82|-2.51|time vs cycles, cycles vs instructions|
|panel|web|249135|70124|-3.59|-5.36|+0.36|time vs cycles, core mix|
|heldout|aftershocks|270654|90851|+1.87|-6.01|-10.92|time vs cycles, cycles vs instructions|
|heldout|bacterial-DNA|296464|106133|-3.87|-6.24|**+6.08**|time vs cycles|
|heldout|birdsong|1262822|528480|-5.30|-6.80|+0.27|time vs cycles, core mix|
|heldout|chembl|455736|138050|-0.03|-7.73|-3.62||
|heldout|code-languages|1570133|692580|-2.00|-7.68|-3.23|core mix|
|heldout|code-projects|787212|318744|-1.78|-7.69|-5.43||
|heldout|earthquakes|18356263|9422584|-10.01|-12.71|-7.36||
|heldout|heart-rhythm|3359324|1521740|-2.64|-8.49|+1.56|time vs cycles|
|heldout|heartbeats|2502853|1042968|-2.87|-7.12|-2.43||
|heldout|hiv|388190|122627|+0.94|-7.86|-4.24|time vs cycles, cycles vs instructions, core mix|
|heldout|human-DNA|259466|78421|+3.79|-6.53|+3.25|cycles vs instructions, core mix|
|heldout|meetings|49399052|26101557|-15.53|-19.87|-16.53||
|heldout|music|55670|16505|-2.00|-7.15|+2.08|time vs cycles|
|heldout|overlapped-voices|14304153|8151454|-10.29|-14.29|-4.04||
|heldout|pacific|385422|132588|-4.21|-5.83|+0.02|time vs cycles|
|heldout|patches|1249366|450950|-5.34|-6.53|-5.70||
|heldout|phone-motion|3624119|1779067|-4.84|-9.39|-7.33||
|heldout|plays|18570409|9044090|-4.17|-14.18|-9.79||
|heldout|pubmed|70911|11144|-2.87|-5.53|+2.93|time vs cycles|
|heldout|questions|207227|59612|+1.61|-5.39|+4.79|cycles vs instructions|
|heldout|server-logs|10889559|5418956|-16.57|-15.11|-13.81||
|heldout|sleep|3332599|1559571|-5.92|-8.85|-11.48||
|heldout|soundscapes|10985592|5659190|-7.15|-13.29|-10.74||
|heldout|states|417583|145255|+1.82|-5.96|-4.50|time vs cycles, cycles vs instructions, core mix|
|heldout|station|2982441|1251715|-9.46|-7.28|-4.97|core mix|
|heldout|swissprot|4150282|1952643|-5.25|-9.06|-1.79||
|heldout|trembl|974578|367731|-4.12|-7.09|+0.96|time vs cycles|
|heldout|two-voices|16740042|9331985|-12.07|-14.79|-6.06||
|heldout|web|143141|39167|+1.36|-5.35|+4.67|cycles vs instructions|
|third|aftershocks|294808|101765|-3.25|-6.22|**+6.81**|time vs cycles|
|third|bacterial-DNA|209580|60020|-1.34|-6.12|-0.41||
|third|birdsong|2664403|1185915|-3.08|-8.21|**+5.09**|time vs cycles|
|third|chembl|434595|132694|-1.20|-7.75|-4.56|core mix|
|third|earthquakes|22711230|11293006|-6.11|-13.43|-5.92||
|third|heart-rhythm|1367499|642653|-2.74|-8.38|**+10.22**|time vs cycles|
|third|heartbeats|3372057|1498120|-2.84|-8.16|-2.37||
|third|hiv|126066|40116|-3.60|-8.01|+1.62|time vs cycles, core mix|
|third|human-DNA|246133|73394|+4.84|-6.57|-2.07|time vs cycles, cycles vs instructions|
|third|meetings|8164816|4116089|-4.89|-11.67|-4.62||
|third|pacific|970565|387372|-5.11|-6.30|-3.88||
|third|patches|396008|141944|-3.17|-7.43|-1.44||
|third|pubmed|72137|11060|-1.05|-5.75|-0.56||
|third|questions|204876|58757|-5.30|-5.51|-1.80||
|third|server-logs|11658245|5815805|-13.86|-15.18|-13.45||
|third|sleep|926863|402105|-4.34|-7.96|+3.26|time vs cycles|
|third|states|15285|5199|-0.66|-7.86|-0.26||
|third|station|2295272|987361|-2.77|-6.89|-3.90||
|third|swissprot|2502192|1139310|-4.44|-7.37|-2.75||
|third|trembl|1043120|401232|+1.86|-6.69|-2.71|time vs cycles, cycles vs instructions|
|third|web|142417|38880|**+6.98**|-5.34|**+6.44**|cycles vs instructions, core mix|
|large|chembl|4318631|1528521|-5.53|-9.40|-4.44||
|large|mars|7254004|2962419|-1.51|-5.28|+0.15|time vs cycles|
|large|pacific|5059909|1977584|+1.03|-4.77|-2.72|time vs cycles, cycles vs instructions|
|large|pubmed|1245496|207238|-0.49|-3.39|+1.95|time vs cycles|
|large|questions|3074482|1057426|-0.76|-3.85|-2.33||
|large|states|5372032|2144456|-8.04|-4.75|-6.70||
|large|station|32533338|15375665|-7.62|-10.60|-6.91||
|large|swissprot|8349842|3496273|-1.27|-6.45|-4.36||
|large|trembl|12499702|5469486|-7.78|-8.79|-1.14||
|large|web|2402518|777876|-0.54|-3.62|-1.32||
|scale|chembl|33632152|15365002|-5.92|-14.66|-1.96||
|scale|mars|125199259|59055055|-8.19|-11.49|-6.76||
|scale|pacific|69259419|30918800|-7.52|-8.54|-7.95||
|scale|pubmed|17876783|3656459|-1.64|-4.16|-1.42||
|scale|swissprot|63124344|27869502|-7.55|-9.48|-9.25||
|scale|trembl|162663233|77570814|-11.85|-18.19|-12.67||
|scale|web|32279330|12865996|-1.79|-5.17|-3.12||
|equal|clumps|2191846|1061049|-1.60|-8.76|-1.74||
|equal|offset|225256600|112609143|-31.75|-36.33|-32.78||
|equal|shared|252000176|125979042|-32.09|-37.36|-35.47||
|equal|spread|215210|90342|+0.01|-8.22|+0.68|cycles vs instructions|
|equal|uniform|637|165|+1.06|-7.76|+1.04|cycles vs instructions|
|stress|planted|2574|643|+0.01|-7.48|-1.12|time vs cycles, cycles vs instructions|
|stress|stress|120546378|112794625|-7.92|-7.86|-4.71||
|inverse|shear-clumps|2190579|1060088|-2.71|-8.74|-2.76|core mix|
|inverse|shear-offset|1208290|580591|-2.27|-8.51|-0.09|core mix|
|inverse|shear-shared|188802|77275|-2.43|-8.07|-3.75|core mix|
|inverse|trans-clumps|2195279|1061958|-4.45|-8.74|-1.85||
|inverse|trans-offset|195725|80917|-1.28|-7.96|-2.69||
|inverse|trans-shared|193668|79649|+0.12|-7.93|+1.69|cycles vs instructions|
|g-shifted|shift21|241880852|120845163|-34.00|-37.01|-37.59||
|g-shifted|step128|195095|80336|-0.55|-7.94|-2.04||
|g-shifted|step37|1993368|973760|-1.76|-9.33|-2.62||
|g-shifted|step5|151272637|75649582|-29.69|-32.50|-32.18||
|g-shifted|step64|217508|93426|-2.52|-7.91|-5.97||
|g-shifted|wrap|216038404|107999120|-32.49|-35.96|-38.86||
|traps|hidden|3871951|1893433|-7.11|-12.59|-4.80||
|traps|seen|3854865|1885580|-6.24|-12.67|-5.28||
|traps|shuffled|3856832|1886869|-5.99|-12.59|-4.65||
