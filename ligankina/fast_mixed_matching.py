def aggregate_class_gradients(class_gradients, sample_counts):
    if len(class_gradients) != len(sample_counts) or not sample_counts or min(sample_counts) <= 0:
        raise ValueError("Для каждого класса нужны градиенты и положительное число объектов")
    total = sum(sample_counts)
    weights = [count / total for count in sample_counts]
    aggregated = []
    for gradients in zip(*class_gradients):
        mean = gradients[0] * weights[0]
        for gradient, weight in zip(gradients[1:], weights[1:]):
            mean = mean + gradient * weight
        aggregated.append(mean)
    return tuple(aggregated)


def fast_mixed_callbacks(class_match, mixed_match, num_classes, mixed_weight):
    if mixed_weight == 0:
        return class_match, None

    syn_by_class = []
    real_by_class = []

    def class_callback(g_syn, g_real):
        if len(syn_by_class) >= num_classes:
            raise RuntimeError("Предыдущие градиенты не использованы. Создайте функции сопоставления заново.")
        loss = class_match(g_syn, g_real)
        syn_by_class.append(g_syn)
        real_by_class.append(tuple(gradient.detach() for gradient in g_real))
        return loss

    def mixed_callback(model, real_mix, real_labels, images, labels, match_fn):
        try:
            if len(syn_by_class) != num_classes:
                raise RuntimeError("Ожидалась одна пара сохранённых градиентов на класс")
            real_counts = real_labels.bincount(minlength=num_classes).tolist()
            syn_counts = labels.bincount(minlength=num_classes).tolist()
            g_real = aggregate_class_gradients(real_by_class, real_counts)
            g_syn = aggregate_class_gradients(syn_by_class, syn_counts)
            return mixed_match(g_syn, g_real)
        finally:
            syn_by_class.clear()
            real_by_class.clear()

    return class_callback, mixed_callback
