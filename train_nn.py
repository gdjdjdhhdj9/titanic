import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import random
from pathlib import Path

import torch
import torch.nn as nn

from nn_model import MyNN
from nn_data_preparation import prepare_data
from config import config


# Фиксируем начальные состояния генераторов случайных чисел для воспроизводимости.
random.seed(config.general.seed)
np.random.seed(config.general.seed)
torch.manual_seed(config.general.seed)
torch.cuda.manual_seed_all(config.general.seed)

# Делаем операции cuDNN детерминированными ценой возможного снижения скорости.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_nn():
    # Готовим обучающую, валидационную и тестовую выборки.
    train_loader, val_loader, test_loader = prepare_data(True, (pd.read_csv(Path(config.paths.path_to_train_data))))

    # Создаём модель с размерностью входа, соответствующей подготовленным признакам.
    model = MyNN(train_loader.dataset[0][0].shape[0], 2).to(device)

    # Выбираем класс оптимизатора и его параметры из конфигурации.
    opt_class = getattr(torch.optim, config.nn.optimizer.name)
    opt = opt_class(model.parameters(), lr=config.nn.optimizer.params.lr, weight_decay=config.nn.optimizer.params.weight_decay)

    # Создаём функцию потерь, указанную в конфигурации.
    loss_class = getattr(nn, config.nn.loss.name)
    loss_classification = loss_class()

    # Настраиваем планировщик, уменьшающий learning rate при отсутствии улучшений.
    scheduler_class = getattr(torch.optim.lr_scheduler, config.nn.scheduler.name)
    lr_scheduler = scheduler_class( opt,  #оптимизатор
                                    mode = config.nn.scheduler.params.mode,  #'max' или 'min' - следим чтобы отслеживаемый параметр увеличивался()
                                    factor = config.nn.scheduler.params.factor,  #коэфициэнт, на который будет умножен lr
                                    patience = config.nn.scheduler.params.patience, #кол-во эпох без улучшения отслеживаемого пораметров
                                    eps = config.nn.scheduler.params.eps,
                                    )

    # Инициализируем историю метрик и переменные для early stopping.
    train_loss = []
    train_acc = []
    val_loss = []
    val_acc = []
    lr_list = []
    best_loss = None
    best_model = 0
    count = 0

    # Основной цикл обучения по эпохам.
    for epoch in range(config.nn.training.num_epochs):
        model.train()
        train_loop = tqdm(train_loader,leave=False)
        running_train_loss = []
        true_answer = 0

        # Выполняем прямой проход, обратное распространение ошибки и обновление весов.
        for x,targets in train_loop:
            targets = targets.reshape(-1).to(device).long()
            pred = model(x)
            loss = loss_classification(pred,targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running_train_loss.append(loss.item())
            mean_train_loss = sum(running_train_loss)/len(running_train_loss)
            true_answer += (pred.argmax(dim=1) == targets).sum().item()
            train_loop.set_description(f'Epoch[{epoch+1}/{config.nn.training.num_epochs}], train_loss = {mean_train_loss:.4f}')

        running_train_acc = true_answer/len(train_loader.dataset)
        train_loss.append(mean_train_loss)
        train_acc.append(running_train_acc)

        # Отключаем режим обучения перед оценкой на валидационной выборке.
        model.eval()
        # Во время валидации градиенты не требуются.
        with torch.no_grad():
            running_val_loss = []
            true_answer = 0

            for x, targets in val_loader:
                targets = targets.reshape(-1).to(device).long()
                pred = model(x)
                loss = loss_classification(pred,targets)
                running_val_loss.append(loss.item())
                mean_val_loss = sum(running_val_loss)/len(running_val_loss)
                true_answer += (pred.argmax(dim=1) == targets).sum().item()

            running_val_acc = true_answer/len(val_loader.dataset)
            val_loss.append(mean_val_loss)
            val_acc.append(running_val_acc)

        # Передаём validation loss планировщику и сохраняем текущий learning rate.
        lr_scheduler.step(mean_val_loss)
        lr = lr_scheduler._last_lr[0]
        lr_list.append(lr)
        print((f'Epoch [{epoch+1}/{config.nn.training.num_epochs}], train_loss = {mean_train_loss:.4f}, train_acc = {running_train_acc:.4f},  val_loss = {mean_val_loss:.4f}, val_acc = {running_val_acc:.4f}, lr = {lr:.4f}'))

        # Сравниваем текущую validation loss с лучшим достигнутым результатом.
        if best_loss is None:
            best_loss = mean_val_loss

        if mean_val_loss < best_loss:
            best_loss = mean_val_loss
            count = 0

            # Сохраняем веса модели, показавшей лучший результат на валидации.
            if best_model == 0:
                torch.save(model.state_dict(), f'{config.paths.path_to_best_nn_model}/best_model.pt')
                best_model = epoch+1
            else:
                os.remove(f'{config.paths.path_to_best_nn_model}/best_model.pt')
                torch.save(model.state_dict(), f'{config.paths.path_to_best_nn_model}/best_model.pt')
                best_model = epoch+1

            print(f'На эпохе - {epoch+1}, сохранена модель со значениями функции acc на валидации - {running_val_acc:.4f}, и значениями loss - {mean_val_loss:.4f}', end='\n\n')

        # Досрочно завершаем обучение при слишком долгом отсутствии улучшений.
        if count >= config.nn.training.early_stopping_epochs:
            print(f'\033[31Обучение остановлено на {epoch+1} эпохе.\033[0m')
            break

        count += 1

    # Загружаем лучший чекпоинт и оцениваем его на отложенной тестовой выборке.
    model.load_state_dict(torch.load(f'{config.paths.path_to_best_nn_model}/best_model.pt'))
    model.eval()
    with torch.no_grad():
        running_test_loss = []
        true_answer = 0
        for x, targets in test_loader:
            targets = targets.reshape(-1).to(torch.long) 
            pred = model(x)
            loss = loss_classification(pred,targets)
            running_test_loss.append(loss.item())
            true_answer += (pred.argmax(dim=1) == targets).sum().item() 

        mean_test_loss = sum(running_test_loss)/len(running_test_loss)
        running_test_acc = true_answer/len(test_loader.dataset) 

        print(f'Финальная точность на тестовом наборе: {running_test_acc:.4f}, loss = {mean_test_loss:.4f}')

        
