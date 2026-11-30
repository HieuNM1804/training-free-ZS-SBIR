from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import functional as F
from reference_data_augs import create_standard_clip_transforms,MultiViewCropAndFlip

class Views(torch.utils.data.Dataset):
    def __init__(self,paths):
        self.paths=paths;self.base,self.preprocess=create_standard_clip_transforms()
        self.crop=transforms.RandomResizedCrop(224)

    def generate(self,image):
        result=[self.preprocess(self.base(image))];records=[[0,0,image.height,image.width,0]]
        for _ in range(63):
            i,j,h,w=self.crop.get_params(image,self.crop.scale,self.crop.ratio)
            cropped=F.resized_crop(image,i,j,h,w,self.crop.size,self.crop.interpolation,antialias=self.crop.antialias)
            flip=bool(torch.rand(1)<.5)
            if flip:cropped=F.hflip(cropped)
            result.append(self.preprocess(cropped));records.append([i,j,h,w,int(flip)])
        return torch.stack(result),torch.tensor(records)

    def __len__(self):return len(self.paths)

    def __getitem__(self,index):
        torch.manual_seed(42+index)
        with Image.open(self.paths[index]) as image:return self.generate(image.convert('RGB'))

    def fixture(self):
        with Image.open(self.paths[0]) as image:
            image=image.convert('RGB');torch.manual_seed(42);ours,_=self.generate(image)
            torch.manual_seed(42);reference=torch.stack(MultiViewCropAndFlip(self.base,self.preprocess,n_views=63)(image))
        error=float((ours-reference).abs().max());assert error==0
        return dict(author_augmentation_max_error=error,views=64)
