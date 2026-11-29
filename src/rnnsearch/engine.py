import torch


def train(model, dataloader, loss_fn, optimizer, device, pad_id):
    model.train()
    total_loss = 0.0
    total_tokens = 0
    for src, src_len, target in dataloader:
        src, src_len, target = src.to(
            device), src_len.to(device), target.to(device)
        dec_in, targets = target[:, :-1], target[:, 1:]
        pred = model(src, src_len, dec_in)  # (B, T-1, vocab)
        # not include bos
        targets = target[:, 1:].to(device)  # (B, T-1)
        loss = loss_fn(pred.reshape(-1, pred.size(-1)), targets.reshape(-1))
        n = (targets != pad_id).sum().item()
        total_loss += loss.item() * n
        total_tokens += n

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return total_loss / total_tokens


def test(model, dataloader, loss_fn, device, pad_id):
    model.eval()
    total_loss, total_tokens = 0, 0
    for src, src_len, target in dataloader:
        with torch.no_grad():
            src, src_len, target = src.to(
                device), src_len.to(device), target.to(device)
            dec_in, targets = target[:, :-1], target[:, 1:]
            pred = model(src, src_len, dec_in)  # (B, T-1, vocab)
            loss = loss_fn(pred.reshape(-1, pred.size(-1)),
                           targets.reshape(-1))
            n = (targets != pad_id).sum().item()
            total_loss += loss.item() * n
            total_tokens += n
    return total_loss / total_tokens
