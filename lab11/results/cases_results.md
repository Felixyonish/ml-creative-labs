# Сложные случаи: ожидаемое и фактическое поведение

Файл собирает `python -m aml_queue run`, полные запросы и ответы в api_examples.json.

| Случай | Что подается | Ожидается | Фактически | Совпало |
|---|---|---|---|---|
| normal | синтетический закрытый период: 40 транзакций, 50 связей, k = 5 | 200, ok; 5 карточек по убыванию risk | 200, ok, очередь 0002 0008 0004 0005 0001 | да |
| knowledge_decision | решение «подозрительная» о транзакции 9000000001, соседе первого места | 200, recorded | 200, recorded | да |
| knowledge | тот же период после решения о соседе | 200, ok; тот же порядок; в карточке первого места решение о соседе | 200, ok, очередь 0002 0008 0004 0005 0001 | да |
| out_of_range | период из 6 транзакций, у одной признаки в 1000 раз больше обычных | 200, ok; карточка с пометкой out_of_range | 200, ok, очередь 1002 1001 1003 1005 1006 1004 | да |
| empty | пустой список транзакций | 200, no_transactions; пустая | 200, no_transactions | да |
| other_source | 6 чисел перевода PaySim вместо 165 признаков Elliptic | 400, wrong_feature_count | 400, wrong_feature_count | да |
| with_time_step | 166 чисел: номер шага вместе с признаками | 400, wrong_feature_count | 400, wrong_feature_count | да |
| label_field | у транзакции поле class с меткой | 400, forbidden_field | 400, forbidden_field | да |
| not_number | признак строкой "0.5" | 400, feature_must_be_number | 400, feature_must_be_number | да |
| not_finite | признак NaN | 400, feature_not_finite | 400, feature_not_finite | да |
| bad_txid | txId строкой | 400, txid_must_be_integer | 400, txid_must_be_integer | да |
| duplicate_txid | одна транзакция дважды | 400, duplicate_txid | 400, duplicate_txid | да |
| edge_outside | связь с транзакцией не из периода | 400, edge_outside_period | 400, edge_outside_period | да |
| k_zero | k = 0 | 400, k_out_of_range | 400, k_out_of_range | да |
| k_text | k строкой "5" | 400, k_must_be_integer | 400, k_must_be_integer | да |
| not_object | массив [1, 2] вместо объекта | 400, object_required | 400, object_required | да |
| invalid_json | обрезанный JSON | 400, invalid_json | 400, invalid_json | да |
| too_many | 25 001 транзакция | 400, too_many_transactions | 400, too_many_transactions | да |
| decision_invalid | решение «мошенник» | 400, decision_invalid | 400, decision_invalid | да |
| body_too_large | заголовок Content-Length: 200 000 000 байт | 413, body_too_large | 413, body_too_large | да |
| unknown_path | POST /search | 404, not_found | 404, not_found | да |
| health | GET /health | 200, ok | 200, ok | да |
| fallback_no_journal | обычный период, модель недоступна, журнал пуст | 200, fallback; пустая, предупреждение no_journal_decisions | 200, fallback | да |
| fallback_decision | решение «подозрительная» о транзакции 9000000001 | 200, recorded | 200, recorded | да |
| fallback | тот же период после решения | 200, fallback; соседи транзакции с решением, risk = null | 200, fallback, очередь 0002 0007 | да |

Совпало 25 из 25. В столбце «Фактически» у очереди показаны последние 4 цифры txId.
