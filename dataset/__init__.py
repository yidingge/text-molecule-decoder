# from OpenBioMed.open_biomed.datasets.text_based_molecule_editing_dataset import FSMolEdit
from dataset.molecule_captioning_dataset import CheBI20ForMol2Text
# from OpenBioMed.open_biomed.datasets.text_guided_molecule_generation_dataset import CheBI20ForText2Mol
# from OpenBioMed.open_biomed.datasets.protein_text_dataset import MolInstructionsForProteinDesign
# from OpenBioMed.open_biomed.datasets.molecule_question_answering import MQA
# from OpenBioMed.open_biomed.datasets.protein_question_answering import PQA
# from OpenBioMed.open_biomed.datasets.molecule_property_prediction_dataset import MoleculeNet
# from OpenBioMed.open_biomed.datasets.molecule_protein_dataset import PoseBustersV2, CrossDocked

DATASET_REGISTRY = {
    "molecule_text": {
        "Decoder": CheBI20ForMol2Text
    },
}