# Pseudocódigo conceptual de un step DDP
for micro_batch in global_batch.split(across_gpus):
    output = model(micro_batch)             # forward local
    loss = loss_fn(output, labels)           # loss local
    loss.backward()                          # gradientes locales
dist.all_reduce(grads, op=dist.ReduceOp.SUM) # sincronización
grads /= world_size                          # promedio
optimizer.step()                             # mismos pesos en todas las GPUs
optimizer.zero_grad()