import torch
import torch.nn as nn
from model import PMG
from torchvision import transforms
import torchvision
from Resnet import *

transform_test = transforms.Compose([
    transforms.Resize((550, 550)),
    transforms.CenterCrop(448),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

if __name__ == '__main__':
    # cub200 or car
    # attention_name   'no', "se", 'cbam':
    test_set = torchvision.datasets.ImageFolder(root='../dataset/cub200/datas/test',
                                                transform=transform_test)
    model_path = r'E:\20260130\FGVC Good job\fgcv-enhanced-pmg\spp_cbam_epoch_169_com_acc_90.11045909561615_model.pth'
    net_dict = torch.load(model_path)['model_state_dict']
    net = resnet50(pretrained=False)

    net = PMG(net, 512, len(test_set.classes), 'cbam')
    net.load_state_dict(net_dict, strict=False)
    criterion = nn.CrossEntropyLoss()
    net.eval()
    net.cuda()
    use_cuda = torch.cuda.is_available()
    test_loss = 0
    correct = 0
    correct_com = 0
    total = 0
    idx = 0
    device = torch.device("cuda:0")

    test_loader = torch.utils.data.DataLoader(test_set, batch_size=8, shuffle=False, num_workers=0)

    for batch_idx, (inputs, targets) in enumerate(test_loader):
        idx = batch_idx
        if use_cuda:
            inputs, targets = inputs.to(device), targets.to(device)
        output_1, output_2, output_3, output_concat = net(inputs)
        outputs_com = output_1 + output_2 + output_3 + output_concat

        loss = criterion(output_concat, targets)

        test_loss += loss.item()
        _, predicted = torch.max(output_concat.data, 1)
        _, predicted_com = torch.max(outputs_com.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum()
        correct_com += predicted_com.eq(targets.data).cpu().sum()

        print('Step: %d | Loss: %.3f | Acc: %.3f%% (%d/%d) |Combined Acc: %.3f%% (%d/%d)' % (
            batch_idx, test_loss / (batch_idx + 1), 100. * float(correct) / total, correct, total,
            100. * float(correct_com) / total, correct_com, total))

    test_acc = 100. * float(correct) / total
    test_acc_en = 100. * float(correct_com) / total
    test_loss = test_loss / (idx + 1)
    print(test_acc, test_acc_en, test_loss)
