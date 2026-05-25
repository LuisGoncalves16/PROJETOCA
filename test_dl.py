from dataset import get_cifar10_dataset, get_imagenet_dataset, SlowDataset
from dataloader_factory import create_dataloader

IMAGENET_DEFAULT_DIR = (
    "/projects/F202500010HPCVLABUMINHO/uminhocp020/Projeto_CA/data/imagenet"
)


def test_dataset(dataset_name="slow", download=False, imagenet_dir=IMAGENET_DEFAULT_DIR):
    if dataset_name == "cifar":
        dataset = get_cifar10_dataset(download=download)
    elif dataset_name == "imagenet":
        dataset = get_imagenet_dataset(data_dir=imagenet_dir, train=True)
    else:
        dataset = SlowDataset(size=100, delay=0.01)

    print(f"Dataset: {dataset_name}")
    print(f"Tamanho do dataset: {len(dataset)}")

    x, y = dataset[0]
    print("Shape de uma amostra:", x.shape)
    print("Label:", y)

    loader = create_dataloader(
        dataset=dataset,
        batch_size=8,
        num_workers=1
    )

    batch = next(iter(loader))
    images, labels = batch

    print("Shape do batch de imagens:", images.shape)
    print("Shape do batch de labels:", labels.shape)


if __name__ == "__main__":
    test_dataset("slow")
    try:
        test_dataset("cifar", download=False)
    except RuntimeError as exc:
        print(f"CIFAR-10 indisponivel localmente: {exc}")
        print("Se quiseres descarregar o dataset fora do cluster, usa download=True.")
    try:
        test_dataset("imagenet")
    except FileNotFoundError as exc:
        print(f"ImageNet indisponivel neste ambiente: {exc}")
