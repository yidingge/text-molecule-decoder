from typing import Optional

from tasks.multi_modal_tasks.molecule_text_translation import MoleculeCaptioning
# from tasks.multi_modal_tasks.text_guided_molecule_generation import TextGuidedMoleculeGeneration
# from tasks.multi_modal_tasks.molecule_question_answering import MoleculeQA

TASK_REGISTRY = {
    "molecule_text": MoleculeCaptioning,
    # "text_guided_molecule_generation": TextGuidedMoleculeGeneration,
    # "molecule_question_answering": MoleculeQA
}

def check_compatible(task_name: str, dataset_name: Optional[str], model_name: Optional[str]) -> None:
    # Check if the dataset and model supports the task
    # If not, raise NotImplementedError
    pass