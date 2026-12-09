from ultralytics import YOLO
from PIL import Image
import cv2
import glob
import torch
import numpy as np
import cv2
import os
import numpy as np
from sklearn.metrics import f1_score
from math import sqrt
from matplotlib import pyplot as plt
import argparse

import json
from matplotlib.patches import Rectangle
from ultralytics.utils import ops

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

class StructureMeasure(object):
    def __init__(self):
        self.eps=np.finfo(np.double).eps

    def _Object(self,GT,pred):
        x=np.mean(pred[GT])
        sigma_x=np.std(pred[GT])
        score=2*x/(x*x+1+sigma_x+self.eps)
        return score

    def _S_object(self,GT,pred):
        #compute the similarity of the foreground
        pred_fg=pred.copy()
        pred_fg[~GT]=0
        O_FG=self._Object(GT,pred_fg)

        #compute the similarity of the background
        pred_bg=1-pred.copy()
        pred_bg[GT]=0
        O_BG=self._Object(~GT,pred_bg)

        #combine foreground and background
        u=np.mean(GT)
        Q=u*O_FG+(1-u)*O_BG
        return Q

    def _centroid(self,GT):
        rows,cols=GT.shape
        if np.sum(GT)==0:
            X=round(cols/2)
            Y=round(rows/2)
        else:
            total=np.sum(GT)
            i=range(cols)
            j=range(rows)
            X=int(round(np.sum(np.sum(GT,axis=0)*i)/total))+1
            Y=int(round(np.sum(np.sum(GT,axis=1)*j)/total))+1
        return (X,Y)

    def _divide_GT(self,GT,X,Y):
        rows,cols=GT.shape
        area=rows*cols
        LT=GT[0:Y,0:X]
        RT=GT[0:Y,X:cols]
        LB=GT[Y:rows,0:X]
        RB=GT[Y:rows,X:cols]

        w1=((X)*(Y))/area
        w2=((cols-X)*(Y))/area
        w3=((X)*(rows-Y))/area
        w4=1-w1-w2-w3
        return (LT,RT,LB,RB,w1,w2,w3,w4)

    def _divide_pred(self,pred,X,Y):
        rows, cols = pred.shape
        area = rows * cols
        LT = pred[0:Y, 0:X]
        RT = pred[0:Y, X:cols]
        LB = pred[Y:rows, 0:X]
        RB = pred[Y:rows, X:cols]
        return (LT, RT, LB, RB)

    def _ssim(self,GT,pred):
        rows,cols=GT.shape
        N=rows*cols
        x=np.mean(pred)
        y=np.mean(GT)
        sigma_x2 = np.sum((pred-x)**2)/(N-1+self.eps)
        sigma_y2 = np.sum((GT - y) ** 2) / (N - 1 + self.eps)
        sigma_xy=np.sum((pred-x)*(GT-y))/(N - 1 + self.eps)
        alpha=4*x*y*sigma_xy
        beta=(x**2+y**2)*(sigma_x2+sigma_y2)
        if alpha!=0:
            Q=alpha/(beta+np.finfo(np.double).eps)
        elif alpha==0 and beta==0:
            Q=1.0
        else:
            Q=0
        return Q

    def _S_region(self,GT,pred):
        X,Y=self._centroid(GT)
        GT_LT,GT_RT,GT_LB,GT_RB,w1,w2,w3,w4=self._divide_GT(GT,X,Y)

        Pred_LT,Pred_RT,Pred_LB,Pred_RB=self._divide_pred(pred,X,Y)
        Q1 = self._ssim(GT_LT,Pred_LT)
        Q2 = self._ssim(GT_RT, Pred_RT)
        Q3 = self._ssim(GT_LB, Pred_LB)
        Q4 = self._ssim(GT_RB, Pred_RB)
        Q=w1*Q1+w2*Q2+w3*Q3+w4*Q4
        return Q

    def _minmiax_norm(self,X,ymin=0,ymax=1):
        X = (ymax - ymin) * (X - np.min(X)) / (np.max(X) - np.min(X)) + ymin
        return X

    def _prepare_data(self,GT_path,pred_path):
        pred = np.array(Image.open(pred_path)).astype(np.double)
        GT = np.array(Image.open(GT_path)).astype(np.bool)

        if len(pred.shape)!=2:
            pred=0.2989*pred[:,:,0]+0.5870*pred[:,:,1] + 0.1140*pred[:,:,2]
        if len(GT.shape) != 2:
            GT = GT[:, :, 0]
        #judge channel
        assert len(pred.shape)==2,"Pred should be one channel!"
        assert len(GT.shape)==2,"Ground Truth should be one channel!"
        #normalize
        if np.max(pred)==255:
            pred=(pred/255)
        pred=self._minmiax_norm(pred,0,1)
        return GT,pred

    def __call__(self,GT_path,pred_path):
        # GT,pred=self._prepare_data(GT_path,pred_path)
        GT = GT_path.astype(np.bool_)
        pred = pred_path.astype(np.double)
        meanGT=np.mean(GT)
        if meanGT==0:#ground truth is balck
            x=np.mean(pred)
            Q=1.0-x
        elif meanGT==1:#ground truth is white
            x=np.mean(pred)
            Q=x
        else:
            alpha=0.5
            Q=alpha*self._S_object(GT,pred)+(1-alpha)*self._S_region(GT,pred)
            if Q<0:
                Q=0
        return Q




class EnhancedAlignmentMeasure:
    def __init__(self):
        self.eps=np.finfo(np.double).eps

    def _prepare_data(self,GT_path,pred_path):
        pred = np.array(Image.open(pred_path)).astype(np.bool)
        GT = np.array(Image.open(GT_path)).astype(np.bool)
        if len(pred.shape)!=2:
            pred=pred[:,:,0]
        if len(GT.shape) != 2:
            GT = GT[:, :, 0]

        #judge channel
        assert len(pred.shape)==2,"Pred should be one channel!"
        assert len(GT.shape)==2,"Ground Truth should be one channel!"
        return GT,pred

    def _EnhancedAlignmnetTerm(self,align_Matrix):
        enhanced=((align_Matrix+1)**2)/4
        return enhanced

    def _AlignmentTerm(self,dGT,dpred):
        mean_dpred=np.mean(dpred)
        mean_dGT=np.mean(dGT)
        align_dpred=dpred-mean_dpred
        align_dGT=dGT-mean_dGT
        align_matrix=2*(align_dGT*align_dpred)/(align_dGT**2+align_dpred**2+self.eps)
        return align_matrix

    def __call__(self,GT_path,pred_path):
        # GT,pred=self._prepare_data(GT_path,pred_path)
        GT = GT_path.astype(np.bool_)
        pred = pred_path.astype(np.double)
        dGT,dpred=GT.astype(np.float64),pred.astype(np.float64)
        if np.sum(GT)==0:#completely black
            enhanced_matrix=1-dpred
        elif np.sum(~GT)==0:
            enhanced_matrix=dpred
        else:
            align_matrix=self._AlignmentTerm(dGT,dpred)
            enhanced_matrix=self._EnhancedAlignmnetTerm(align_matrix)
        rows,cols= GT.shape
        score=np.sum(enhanced_matrix)/(rows*cols-1+self.eps)
        return score


def intersectionAndUnion(imPred, imLab, numClass):

	# imPred = imPred * (imLab>0)

	# Compute area intersection:
	intersection = imPred * (imPred==imLab)
	(area_intersection,_) = np.histogram(intersection, bins=numClass, range=(1, numClass))

	# Compute area union:
	(area_pred,_) = np.histogram(imPred, bins=numClass, range=(1, numClass))
	(area_lab,_) = np.histogram(imLab, bins=numClass, range=(1, numClass))
	area_union = area_pred + area_lab - area_intersection
	area_sum = area_pred + area_lab
    
	return (area_intersection, area_union, area_sum)

# select the device for computation
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"using device: {device}")

if device.type == "cuda":
    # use bfloat16 for the entire notebook
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
elif device.type == "mps":
    print(
        "\nSupport for MPS devices is preliminary. SAM 2 is trained with CUDA and might "
        "give numerically different outputs and sometimes degraded performance on MPS. "
        "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
    )

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

sam2_checkpoint = "./checkpoints/sam2_hiera_large.pt"
model_cfg = "sam2_hiera_l.yaml"

sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=device)

predictor = SAM2ImagePredictor(sam2_model)


################################################################################################################################
def main():
    parser = argparse.ArgumentParser()
    # Required parameters
    parser.add_argument("--dataset", choices=["Kvasir", "CVC-ColonDB", "CVC-ClinicDB", "ETIS", "CVC-300", "PolypGen", "SUN-SEG"], default="PolypGen",
                        help="Which downstream task.")
    parser.add_argument("--checkpoint_add", default="./runs/detect/yolov8l/weights/best.pt",
                    help="YOLO pre-trained model address.")
    parser.add_argument("--use_latRep", action='store_true')
    parser.add_argument("--use_imgDom", action='store_true',
                        help="Use Image Domain (Decoded Images) from Latent Representation Domain.")  
    parser.add_argument("--DT_weights", default="",
                        help="Domain Translator weights address.")
    parser.add_argument("--SAM2_weights", default="",
                        help="SAM2 weights address.")
    parser.add_argument("--output_dir", default="./results",
                        help="Directory to save the results.")
    parser.add_argument("--bpp", default="100",
                        help="bpp value for Latent Representation Domain. Default is 100.")
    parser.add_argument("--plot_gt_bbxs", action='store_true')
    args = parser.parse_args()
    
    print("Arguments: ", args)

    os.makedirs(args.output_dir, exist_ok=True)
    use_latRep = args.use_latRep
    use_imgDom = args.use_imgDom
    plot_gt_bbxs = args.plot_gt_bbxs
    if use_latRep:
        import sys
        # sys.path.insert(0, '<src folder of the pre-split CoMBINNe repo>/')
        # from CoMBINNe.Compressed_Dom_Processing.Segmentation.SAM2.Models.DomainTranslator import DomainTranslator
        from cdip_segmentation.SAM2.Models.DomainTranslator import DomainTranslator  # cdip-segmentation package
        DT = DomainTranslator( in_channels=160, 
                            out_channels=144, 
                            input_size=(30, 40),
                            output_size=(256, 256),
                            arch_idx=1,
                            ).to(device)
        
        predictor.model.image_encoder.trunk.patch_embed = DT
        if args.SAM2_weights != "":
            predictor.model.load_state_dict(torch.load(args.SAM2_weights, map_location=device))
            print(f"SAM2 weights loaded from {args.SAM2_weights}")
        if args.DT_weights != "":
            # DT.load_state_dict(torch.load(args.DT_weights, map_location=device))
            predictor.model.load_state_dict(torch.load(args.DT_weights, map_location=device))
            print(f"Domain Translator weights loaded from {args.DT_weights}")

    yolo_model = YOLO(args.checkpoint_add) 
    print("YOLO model:", yolo_model)
    

################################################################################################################################
    if args.dataset == "Kvasir":
        numClass = 1
        image_list = image_list = glob.glob("./Kvasir/Kvasir/valid/images/*.jpg")
        arr=len(image_list)
        area_intersection = np.zeros((numClass, arr))
        area_union = np.zeros((numClass, arr))
        area_sum = np.zeros((numClass, arr))
        for i in range(arr):
            img_path = image_list[i]
            image_name = img_path.split('/')[-1]
            csv_path = "./Kvasir/Kvasir-SEG/Kvasir-SEG/masks/" + image_name  
            ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            boxes = results[0].boxes
            if boxes.shape[0] == 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0]
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box[None, :],
                    multimask_output=False,
                )
                pred_mask = masks[0]
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
            if boxes.shape[0] > 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0].reshape(-1,4)
                for z in range(boxes.shape[0]-1):
                    input_box =np.concatenate((input_box, boxes.xyxy[z+1].reshape(-1,4)), axis=0)
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                for k in range(len(masks)):
                    if k == 0:
                        pred_mask = masks[k][0]
                    else:
                        pred_mask = (pred_mask + masks[k][0]).clip(0,1)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)

        IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
        Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
        print(f"Dataset = Kvasir2 | mIoU = {IoU} | mDice = {Dice}")
################################################################################################################################
    elif  args.dataset == "ColonDB" :


        numClass = 1
        image_list = image_list = glob.glob("./CVC_colondb/CVC_colondb/valid/images/*.png")
        arr=len(image_list)
        area_intersection = np.zeros((numClass, arr))
        area_union = np.zeros((numClass, arr))
        area_sum = np.zeros((numClass, arr))
        for i in range(arr):
            img_path = image_list[i]
            image_name = img_path.split('/')[-1]
            csv_path = "./CVC_colondb/CVC-ColonDB/masks/" + image_name  
            ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            boxes = results[0].boxes
            if boxes.shape[0] == 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0]
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box[None, :],
                    multimask_output=False,
                )
                pred_mask = masks[0]
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
            if boxes.shape[0] > 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0].reshape(-1,4)
                for z in range(boxes.shape[0]-1):
                    input_box =np.concatenate((input_box, boxes.xyxy[z+1].reshape(-1,4)), axis=0)
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                for k in range(len(masks)):
                    if k == 0:
                        pred_mask = masks[k][0]
                    else:
                        pred_mask = (pred_mask + masks[k][0]).clip(0,1)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
        
        IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
        Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
        print(f"Dataset = CVC_colondb2 | mIoU = {IoU} | mDice = {Dice}")

################################################################################################################################
    elif  args.dataset == "CVC-ClinicDB" :
        with torch.no_grad():

            numClass = 1
            # root_path = "<absolute path of the CVC-ClinicDB folder>"  (previous: absolute path)
            from cdip_core import paths as cdip_paths
            root_path = cdip_paths.WORKSPACE + "/Segmentation/datasets/CVC-ClinicDB"
            # image_list = glob.glob("./CVC_clinicdb/CVC_clinicdb/valid/images/*.png")
            if use_latRep:
                # image_list = glob.glob(root_path + "/CVC_clinicdb/JPEG-AI/012bpp/LatRep/images/test/*.pt")
                image_list = glob.glob(root_path + f"/CVC_clinicdb/JPEG-AI/{args.bpp}bpp/LatRep/images/test/*.pt")
            elif use_imgDom:
                image_list = glob.glob(root_path + f"/CVC_clinicdb/JPEG-AI/{args.bpp}bpp/ImgDom/images/test/*.png")
            else:
                image_list = glob.glob(root_path + "/CVC_clinicdb/CVC_clinicdb/valid/images/*.png")
            arr = len(image_list)
            area_intersection = np.zeros((numClass, arr))
            area_union = np.zeros((numClass, arr))
            area_sum = np.zeros((numClass, arr))
            
            for i in range(arr):
                img_path = image_list[i]
                image_name = img_path.split('/')[-1]
                # csv_path = "./CVC_clinicdb/PNG/Ground Truth/" + image_name  
                if use_latRep or use_imgDom:
                    image_name = image_name.split('_')[1] + '.png'
                csv_path = root_path + "/CVC_clinicdb/PNG/Ground Truth/" + image_name  
                ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
                # image = Image.open(image_list[i])
                if use_latRep:
                    latRepCfg = {
                        "enable": True,
                        "orig_img_size": [288,  384, 3],
                        "Formatting": {
                            "Input_Prefix": "YHat_",
                            "Input_Suffix": "standard",
                            "Input_Format": "8bit_sRGB",
                            # "Input_bpp": "012", 
                            "Input_bpp": args.bpp, 
                            "Input_Extension": "pt"
                        },
                        "load_PD_data": {
                            "enable": True,
                            "Formatting": {
                                "Input_Prefix": "VM_",
                                "Input_Suffix": "standard",
                                "Input_Format": "8bit_sRGB",
                                # "Input_bpp": "100", 
                                "Input_bpp": args.bpp, 
                                "Input_Extension": "png"
                            }
                        }
                    }
                    imgDom_path = str(image_list[i]).replace("/LatRep/", "/ImgDom/").replace(latRepCfg["Formatting"]["Input_Prefix"], latRepCfg["load_PD_data"]["Formatting"]["Input_Prefix"])
                    imgDom_path = imgDom_path.replace(latRepCfg["Formatting"]["Input_Extension"], latRepCfg["load_PD_data"]["Formatting"]["Input_Extension"])
                    imgDom_img = Image.open(imgDom_path)
                    imgDom_img = np.array(imgDom_img.convert("RGB"))
                    image = torch.load(image_list[i], map_location=torch.device('cpu'))
                    image = image[0]
                    results = yolo_model.predict([image.numpy()], imgsz=640, conf=0.5,
                                                    latRepCfg = latRepCfg
                                                    )
                elif use_imgDom:
                    latRepCfg = {
                        "orig_img_size": [288,  384, 3],
                    }
                    image = Image.open(image_list[i])
                    results = yolo_model.predict([image], imgsz=640, conf=0.5, latRepCfg=latRepCfg) 
                else:
                    image = Image.open(image_list[i])
                    results = yolo_model.predict([image], imgsz=640, conf=0.5)
                    
                if use_latRep or use_imgDom:
                    orig_hw = (latRepCfg["orig_img_size"][0], latRepCfg["orig_img_size"][1])
                else:
                    orig_hw = None
                
                # results = yolo_model.predict([image], imgsz=640, conf=0.5)
                boxes = results[0].boxes
                if boxes.shape[0] == 0:
                    # Handle case with no detected boxes
                    print("No boxes detected")
                    continue
                if boxes.shape[0] == 1:
                    boxes = boxes.cpu().numpy()
                    # image = np.array(image.convert("RGB"))
                    if not use_latRep:
                        image = np.array(image.convert("RGB"))
                    # predictor.set_image(image)
                    predictor.set_image(image, orig_hw=orig_hw)
                    input_box = boxes.xyxy[0]
                    masks, scores, _ = predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=input_box[None, :],
                        multimask_output=False,
                    )
                    pred_mask = masks[0]
                    (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                    print(i)
                if boxes.shape[0] > 1:
                    boxes = boxes.cpu().numpy()
                    # image = np.array(image.convert("RGB"))
                    if not use_latRep:
                        image = np.array(image.convert("RGB"))
                    # predictor.set_image(image)
                    predictor.set_image(image, orig_hw=orig_hw)
                    input_box = boxes.xyxy[0].reshape(-1, 4)
                    for z in range(boxes.shape[0] - 1):
                        input_box = np.concatenate((input_box, boxes.xyxy[z + 1].reshape(-1, 4)), axis=0)
                    masks, scores, _ = predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=input_box,
                        multimask_output=False,
                    )
                    for k in range(len(masks)):
                        if k == 0:
                            pred_mask = masks[k][0]
                        else:
                            pred_mask = (pred_mask + masks[k][0]).clip(0, 1)
                    (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                    print(i)
                
                if plot_gt_bbxs:
                    if use_latRep:
                        ext = ".pt"
                    else:
                        ext = ".png"
                    bboxes_path = str(os.path.join(root_path, image_list[i])).replace("/images/", "/labels/").replace(ext, ".txt")
                    bboxes = np.loadtxt(bboxes_path, delimiter='\t')
                    if bboxes.ndim == 1:
                        bboxes = bboxes.reshape(1, -1)
                    boxes_gt = torch.from_numpy(bboxes[:, 1:])  # Convert to tensor
                    orig_img_size = [288,  384, 3]
                    boxes_gt = ops.xywhn2xyxy(boxes_gt, w = orig_img_size[1], h = orig_img_size[0], padw = 0, padh = 0)
                    
                    # latRepCfg = {
                    #     "orig_img_size": [288,  384, 3],
                    # }
                    # image = Image.open(imgDom_path)
                    # results = yolo_model.predict([image], imgsz=640, conf=0.5, latRepCfg=latRepCfg) 
                    # boxes_gt = results[0].boxes
                    if boxes_gt.shape[0] == 1:
                        boxes_gt = boxes_gt.cpu().numpy()
                        # if not use_latRep:
                        #     image = np.array(image.convert("RGB"))
                        predictor.set_image(image, orig_hw=orig_hw)
                        input_box = boxes_gt[0]
                        masks, scores, _ = predictor.predict(
                            point_coords=None,
                            point_labels=None,
                            box=input_box[None, :],
                            multimask_output=False,
                        )
                        pred_mask_gt = masks[0]
                    if boxes_gt.shape[0] > 1:
                        boxes_gt = boxes_gt.cpu().numpy()
                        # if not use_latRep:
                        #     image = np.array(image.convert("RGB"))
                        predictor.set_image(image, orig_hw=orig_hw)
                        input_box = boxes_gt.reshape(-1, 4)
                        for z in range(boxes_gt.shape[0] - 1):
                            input_box = np.concatenate((input_box, boxes_gt.xyxy[z + 1].reshape(-1, 4)), axis=0)
                        masks, scores, _ = predictor.predict(
                            point_coords=None,
                            point_labels=None,
                            box=input_box,
                            multimask_output=False,
                        )
                        for k in range(len(masks)):
                            if k == 0:
                                pred_mask_gt = masks[k][0]
                            else:
                                pred_mask_gt = (pred_mask_gt + masks[k][0]).clip(0, 1)

                    (area_intersection_gt, area_union_gt, area_sum_gt) = intersectionAndUnion(pred_mask_gt, ground_truth, numClass)
                    num_plots = 4
                else:
                    num_plots = 3
                plt.figure(figsize=(20, 5))
                ax1 = plt.subplot(1, num_plots, 1)
                ax1.set_title(f'Main Image: {image_name}')
                if use_latRep:
                    image = imgDom_img
                ax1.imshow(image)

                for box in boxes.xyxyn:
                    x1, y1, x2, y2 = box
                    x1, y1, x2, y2 = x1 * image.shape[1], y1 * image.shape[0], x2 * image.shape[1], y2 * image.shape[0]
                    rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                    linewidth=2, edgecolor='green', facecolor='none')
                    ax1.add_patch(rect)
                if plot_gt_bbxs:
                    scale_boxes = image.shape[1] / orig_img_size[1]
                    boxes_gt_scaled = boxes_gt * scale_boxes
                    for box in boxes_gt_scaled:
                        x1, y1, x2, y2 = box
                        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                        linewidth=2, edgecolor='blue', facecolor='none')
                        ax1.add_patch(rect)
                plt.subplot(1, num_plots, 2)
                plt.title('Ground Truth Mask')
                plt.imshow(ground_truth, cmap='gray')
                ax = plt.subplot(1, num_plots, 3)
                ax.set_title('Predicted Mask')
                iou = 100.0 * np.sum(area_intersection[:, i]) / (np.spacing(1) + np.sum(area_union[:, i]))
                dice = 100.0 * np.sum(2 * area_intersection[:, i]) / (np.spacing(1) + np.sum(area_sum[:, i]))
                ax.set_xlabel(f"IoU: {iou:.2f} | Dice: {dice:.2f}")
                ax.imshow(pred_mask, cmap='gray')
                # Draw bounding boxes
                for box in boxes.xyxy:
                    x1, y1, x2, y2 = box
                    rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                    linewidth=2, edgecolor='green', facecolor='none')
                    ax.add_patch(rect)
                if plot_gt_bbxs:
                    ax = plt.subplot(1, num_plots, 4)
                    ax.set_title('Predicted Mask (from GT bboxes)')
                    # ax.set_title('Predicted Mask (from DecImg)')
                    iou_gt = 100.0 * np.sum(area_intersection_gt) / (np.spacing(1) + np.sum(area_union_gt))
                    dice_gt = 100.0 * np.sum(2 * area_intersection_gt) / (np.spacing(1) + np.sum(area_sum_gt))
                    ax.set_xlabel(f"IoU: {iou_gt:.2f} | Dice: {dice_gt:.2f}")
                    ax.imshow(pred_mask_gt, cmap='gray')
                    for box in boxes_gt:
                        x1, y1, x2, y2 = box
                        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                        linewidth=2, edgecolor='blue', facecolor='none')
                        ax.add_patch(rect)
                # plt.show()
                # if use_latRep or use_imgDom:
                #     plt.savefig(f"{args.output_dir}/{image_name.split('.')[0]}.png")
                # else:
                #     plt.savefig(f"${CDIP_WORKSPACE}/Segmentation/YOLO_SAM2_Results/Test_1/{image_name.split('.')[0]}.png")
                plt.savefig(f"{args.output_dir}/{image_name.split('.')[0]}.png")
                plt.close()
            
            IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
            Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
            print(f"Dataset = CVC_clinicdb2 | mIoU = {IoU} | mDice = {Dice}")
            
            results_dict = {
                "mIoU": IoU[0],
                "mDice": Dice[0]
            }
            json_path = os.path.join(args.output_dir, "results.json")
            with open(json_path, 'w') as f:
                json.dump(results_dict, f, indent=4)

        
################################################################################################################################
    elif  args.dataset == "ETIS" :
   
    
        numClass = 1
        image_list = image_list = glob.glob("./ETIS/ETIS/valid/images/*.png")
        arr=len(image_list)
        area_intersection = np.zeros((numClass, arr))
        area_union = np.zeros((numClass, arr))
        area_sum = np.zeros((numClass, arr))
        for i in range(arr):
            img_path = image_list[i]
            image_name = img_path.split('/')[-1]
            csv_path = "./ETIS/masks/" + image_name  
            ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            boxes = results[0].boxes
            if boxes.shape[0] == 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0]
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box[None, :],
                    multimask_output=False,
                )
                pred_mask = masks[0]
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
            if boxes.shape[0] > 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0].reshape(-1,4)
                for z in range(boxes.shape[0]-1):
                    input_box =np.concatenate((input_box, boxes.xyxy[z+1].reshape(-1,4)), axis=0)
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                for k in range(len(masks)):
                    if k == 0:
                        pred_mask = masks[k][0]
                    else:
                        pred_mask = (pred_mask + masks[k][0]).clip(0,1)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
        
        IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
        Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
        print(f"Dataset = ETIS2 | mIoU = {IoU} | mDice = {Dice}")

    

################################################################################################################################    
    elif  args.dataset == "CVC-300" :

        numClass = 1
        image_list = image_list = glob.glob("./CVC_300/CVC-300/valid/images/*.png")
        arr=len(image_list)
        area_intersection = np.zeros((numClass, arr))
        area_union = np.zeros((numClass, arr))
        area_sum = np.zeros((numClass, arr))
        for i in range(arr):
            img_path = image_list[i]
            image_name = img_path.split('/')[-1]
            csv_path = "./CVC_300/CVC-300/masks/" + image_name  
            ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            boxes = results[0].boxes
            if boxes.shape[0] == 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0]
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box[None, :],
                    multimask_output=False,
                )
                pred_mask = masks[0]
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
            if boxes.shape[0] > 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0].reshape(-1,4)
                for z in range(boxes.shape[0]-1):
                    input_box =np.concatenate((input_box, boxes.xyxy[z+1].reshape(-1,4)), axis=0)
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                for k in range(len(masks)):
                    if k == 0:
                        pred_mask = masks[k][0]
                    else:
                        pred_mask = (pred_mask + masks[k][0]).clip(0,1)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                print(i)
        
        IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
        Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
        print(f"Dataset = CVC_3002 | mIoU = {IoU} | mDice = {Dice}")
    
################################################################################################################################
    elif  args.dataset == "PolypGen" :
    
        numClass = 1
        image_list = glob.glob("./polyp_gen/valid/images/*.jpg")
        arr=len(image_list)
        area_intersection = np.zeros((numClass, arr))
        area_union = np.zeros((numClass, arr))
        area_sum = np.zeros((numClass, arr))
        TP_FN = 0
        TP_FP = 0
        
        for i in range(arr):
            img_path = image_list[i]
            image_name = img_path.split('/')[-1]
            csv_path = "./polyp_gen/valid/masks/" + image_name
            ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            boxes = results[0].boxes
            if boxes.shape[0] < 1:
                pred_mask = np.zeros(ground_truth.shape)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                TP_FN = TP_FN + np.sum(ground_truth)
                TP_FP = TP_FP + np.sum(pred_mask)
                print(i)
            if boxes.shape[0] == 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0]
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box[None, :],
                    multimask_output=False,
                )
                pred_mask = masks[0]
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                TP_FN = TP_FN + np.sum(ground_truth)
                TP_FP = TP_FP + np.sum(pred_mask)
                print(i)
            if boxes.shape[0] > 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0].reshape(-1,4)
                for z in range(boxes.shape[0]-1):
                    input_box =np.concatenate((input_box, boxes.xyxy[z+1].reshape(-1,4)), axis=0)
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                for k in range(len(masks)):
                    if k == 0:
                        pred_mask = masks[k][0]
                    else:
                        pred_mask = (pred_mask + masks[k][0]).clip(0,1)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                TP_FN = TP_FN + np.sum(ground_truth)
                TP_FP = TP_FP + np.sum(pred_mask)
                print(i)
        
        IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
        Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
        
        recal = 1.0 * np.sum(area_intersection, axis=1) / TP_FN
        precision = 1.0 * np.sum(area_intersection, axis=1) / TP_FP
        beta2 = 4
        F_score = (1+beta2)*precision*recal / ((beta2 *precision)+recal)
        
        
        print(f"Dataset = polypgen_n2 | mIoU = {IoU} | Dice ={Dice}| recal = {recal} |precision={precision} |F_score={F_score} ")
            
            
    
################################################################################################################################
    elif  args.dataset == "SUN-SEG" :

        numClass = 1
        image_list  = glob.glob("./data/SUN-SEG/TestEasyDataset/Seen/Frame/*/*.jpg")
        arr=len(image_list)
        area_intersection = np.zeros((numClass, arr))
        area_union = np.zeros((numClass, arr))
        area_sum = np.zeros((numClass, arr))
        TP_FN = 0
        TP_FP = 0
        S_measures = 0
        E_measures = 0
        counter = 0
        S_measure = StructureMeasure()
        E_measure = EnhancedAlignmentMeasure()
        
        for i in range(arr):
            img_path = image_list[i]
            image_name = img_path.split('/')[-1]
            csv_path =  "./data/SUN-SEG/TestEasyDataset/Seen/GT/" + img_path.split('/')[-2] + '/' + img_path.split('/')[-1].split('.')[0] + '.png'
            ground_truth = cv2.imread(csv_path, cv2.IMREAD_GRAYSCALE) / 255
            image = Image.open(image_list[i])
            results = yolo_model.predict([image], imgsz=640, conf=0.5)
            boxes = results[0].boxes
            if boxes.shape[0] == 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0]
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box[None, :],
                    multimask_output=False,
                )
                pred_mask = masks[0]
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                TP_FN = TP_FN + np.sum(ground_truth)
                TP_FP = TP_FP + np.sum(pred_mask)
                S_measures = S_measures + S_measure(ground_truth,pred_mask)
                E_measures = E_measures + E_measure(ground_truth,pred_mask)
                counter +=1
                print(i)
            if boxes.shape[0] > 1:
                boxes = boxes.cpu().numpy()
                image = np.array(image.convert("RGB"))
                predictor.set_image(image)
                input_box = boxes.xyxy[0].reshape(-1,4)
                for z in range(boxes.shape[0]-1):
                    input_box =np.concatenate((input_box, boxes.xyxy[z+1].reshape(-1,4)), axis=0)
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                for k in range(len(masks)):
                    if k == 0:
                        pred_mask = masks[k][0]
                    else:
                        pred_mask = (pred_mask + masks[k][0]).clip(0,1)
                (area_intersection[:, i], area_union[:, i], area_sum[:, i]) = intersectionAndUnion(pred_mask, ground_truth, numClass)
                TP_FN = TP_FN + np.sum(ground_truth)
                TP_FP = TP_FP + np.sum(pred_mask)
                S_measures = S_measures + S_measure(ground_truth,pred_mask)
                E_measures = E_measures + E_measure(ground_truth,pred_mask)
                counter +=1
                print(i)
        
        IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1) + area_union, axis=1)
        Dice = 1.0 * np.sum(2 * area_intersection, axis=1) / np.sum(np.spacing(1) + area_sum, axis=1)
        
        recal = 1.0 * np.sum(area_intersection, axis=1) / TP_FN
        precision = 1.0 * np.sum(area_intersection, axis=1) / TP_FP
        beta2 = 0.3
        F_score = (1+beta2)*precision*recal / ((beta2 *precision)+recal)
        
        S_measures = S_measures / counter
        E_measures = E_measures / counter
        
        print(f"Dataset = Kvasir2 | mIoU = {IoU} | mDice = {Dice} | S_measure = {S_measures} | E_measure = {E_measures} | recal = {recal} |precision={precision} |F_score={F_score} ")


################################################################################################################################
    else:
        print("dataset not supported")


if __name__ == "__main__":
    main()
