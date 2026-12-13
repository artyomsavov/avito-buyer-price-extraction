import re

def norm(x):
    return re.sub('\\s+', ' ', x.lower().replace('ё', 'е')).strip()

def match(left, right):
    l = norm(left.split('Покупатель:')[-1][-115:])
    r = norm(re.split('Продавец:|Покупатель:', right)[0][:90])
    if re.match('^[,.!\\s—-]*(?:я )?(?:не (?:готов[аы]? (?:столько )?платить|потян|осил|вывез)|дорог(?:о|оват)|это (?:очень |слишком )?дорого|мне не по карману)', r) or re.search('(?:не хило|нехило|дороговато|слишком дорого|это дорого|многовато|дорого как для меня)[, .!]*$', l):
        return 'reject'
    if re.search('(?:взять|получить|оформить|дадут|одобрят|нужен|выдают|погасить) (?:авто)?(?:кредит|займ|ипотек)[а-я]*.{0,18}$', l) or re.search('(?:остаток (?:по )?кредиту|платеж по кредиту|задолженность|сумма кредита).{0,14}$', l):
        return 'credit'
    if re.search('(?:мне |нам |уже |другие |другой |другом месте |в другом месте ).{0,16}(?:предлагали|предложили|насчитали|оценили|обозначил|посчитали|озвучили).{0,12}$', l) or re.match('^(?:за [а-я]+ )?(?:мне |нам )?(?:предложили|предлагают|предлагали|насчитали|посчитали|озвучили)', r):
        return 'external'
    if re.search('(?:(?:вызвать|заказать|записаться|запишите|забронировать|хочу записаться).{0,65} за|(?:куплю|заберу|готов купить|готова купить|готов оплатить|готова оплатить) за)$', l) and (not re.search('что входит|что включено|не (?:хочу|готов|куплю|заберу)', l)):
        return 'buy'
    if re.search('(?:мой бюджет|бюджет у (?:меня|нас)|я рассчитывал[аи]? на|я расчитывал[аи]? на|могу предложить|могу заплатить|у меня максимум|у нас максимум|мой максимум)[: ,—-]*(?:до )?$', l) or re.match('^[,. ]*(?:это )?мой (?:максимум|бюджет)', r):
        return 'cap'
    if re.search('(?:стоимость|цена) (?:услуги|процедуры)|что входит|что включено', l) and re.search(' за$', l):
        return 'question'
    return ''

def refine(confirmed, forms, context, j, first, last, original, score):
    _, left, price, right, *_ = context[j]
    kind = match(left, right)
    l = norm(left.split('Покупатель:')[-1][-115:])
    tail = norm(right.split('Продавец:')[0][:85])
    if original == 'NONE':
        if kind == 'buy' and score > 0.09 and re.search('записаться|запишите|забронировать', l) and confirmed:
            return (forms[j], 'confirmed_booking')
        return (original, '')
    if score >= 0.82:
        return (original, '')
    if kind in ('reject', 'credit', 'external'):
        return ('NONE', kind)
    if re.search('(?:рыночн|на авито стоят|на рынке стоят)', l) and re.search('\\bдо$', l):
        for h in range(first, j):
            if re.search('(?:вижу цену|моя цена|мое предложение|хочу за)[: ]*$', norm(context[h][1].split('Покупатель:')[-1])):
                return (forms[h], 'own_vs_market')
    return (original, '')

def fix(texts, price):
    if price == 'NONE':
        return price
    for text in texts:
        if re.fullmatch('\\s*за\\s+' + re.escape(price) + '\\s+не\\s*интересно[ ,.!]*(?:спасибо)?[.! ]*', text, re.I) and (not any((price in z for z in texts if z != text))):
            return 'NONE'
        if re.fullmatch('000(?:₽|р|руб)?', price):
            q = re.search('(?<!\\d)\\d{1,3} {2,}' + re.escape(price) + '(?!\\d)', text)
            if q:
                return q.group()
    return price
