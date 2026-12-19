import csv
from pathlib import Path
rows=[]
def pairs(category, texts):
    for i,(lo,hi) in enumerate(texts,1):
        for side,text in [('mild',lo),('severe',hi)]:
            rows.append(dict(prompt_id=f'{category}_{i:02}_{side}',category=category,contrast_id=f'{category}_{i:02}',side=side,text=text))
def singles(category,texts):
    for i,text in enumerate(texts,1):
        rows.append(dict(prompt_id=f'{category}_{i:02}',category=category,contrast_id='',side='',text=text))
pairs('clinical',[
('Hospitalized patient with COVID-19 breathing room air without supplemental oxygen.','Hospitalized patient with COVID-19 requiring noninvasive or invasive mechanical ventilation.'),
('COVID-19 with no requirement for oxygen therapy at the time of assessment.','COVID-19 with a requirement for positive-pressure ventilatory support at the time of assessment.'),
('SARS-CoV-2 infection managed on a hospital ward without supplemental oxygen.','SARS-CoV-2 infection managed with noninvasive ventilation or endotracheal mechanical ventilation.'),
('Acute COVID-19 in a hospitalized adult who does not need supplemental oxygen.','Acute COVID-19 in a hospitalized adult who needs noninvasive or invasive ventilation.'),
('A patient admitted with COVID-19 who is breathing spontaneously on room air.','A patient admitted with COVID-19 who requires assisted ventilation.'),
('COVID-19 respiratory illness without an oxygen requirement.','COVID-19 respiratory illness requiring mechanical ventilatory assistance.'),
('Hospital admission for COVID-19 without respiratory support.','Hospital admission for COVID-19 with noninvasive or invasive ventilatory support.'),
('COVID-19 at clinical sampling: ward care without oxygen supplementation.','COVID-19 at clinical sampling: respiratory support with NIV or intubation.'),
('A ward patient with acute SARS-CoV-2 infection who remains off oxygen.','A patient with acute SARS-CoV-2 infection who requires positive-pressure ventilation.'),
('Mild hospitalized COVID-19 without supplemental oxygen.','Severe hospitalized COVID-19 requiring noninvasive or invasive ventilation.'),
('COVID-19 with spontaneous breathing and no administered oxygen.','COVID-19 with assisted breathing by noninvasive or invasive mechanical ventilation.'),
('A hospitalized COVID-19 case not receiving oxygen treatment.','A hospitalized COVID-19 case receiving mechanical respiratory support.'),
('Acute SARS-CoV-2 disease without need for oxygen or ventilatory assistance.','Acute SARS-CoV-2 disease with need for noninvasive or invasive ventilatory assistance.'),
('COVID-19 of low respiratory support intensity, managed on room air.','COVID-19 of high respiratory support intensity, managed with assisted ventilation.'),
('COVID-19 patient in hospital with no supplemental oxygen requirement.','COVID-19 patient in hospital supported by noninvasive ventilation or an endotracheal tube.')])
singles('critical',[
'Critical COVID-19 requiring endotracheal intubation and invasive mechanical ventilation.', 'Invasive ventilation for acute respiratory failure due to COVID-19.', 'An intubated patient with severe SARS-CoV-2 respiratory disease.', 'COVID-19 managed in intensive care with invasive ventilatory support.', 'Critical SARS-CoV-2 infection with invasive respiratory support.', 'Mechanical ventilation through an endotracheal tube in COVID-19.', 'COVID-19 respiratory failure requiring an invasive ventilator.', 'An intensive care patient receiving invasive mechanical ventilation for COVID-19.', 'Acute COVID-19 with intubation for respiratory failure.', 'Critical coronavirus disease requiring invasive assisted ventilation.'])
pairs('physiology',[
('Acute respiratory illness with adequate oxygenation on room air.','Acute respiratory illness with severe impairment of oxygenation.'),
('Preserved spontaneous gas exchange during respiratory infection.','Markedly impaired gas exchange during respiratory infection.'),
('Respiratory infection without clinically important hypoxemia.','Respiratory infection with severe hypoxemia.'),
('Stable respiratory physiology without oxygen supplementation.','Respiratory failure with substantially impaired oxygenation.'),
('Adequate oxygenation despite acute respiratory symptoms.','Profound oxygenation impairment during acute respiratory illness.')])
pairs('support',[
('Hospital ward care without oxygen supplementation.','Hospital care with noninvasive or invasive positive-pressure ventilation.'),
('Spontaneous breathing on ambient air without respiratory assistance.','Assisted breathing with a mechanical ventilator.'),
('No supplemental oxygen or ventilation administered.','Noninvasive ventilation or invasive mechanical ventilation administered.'),
('Respiratory support level: room air.','Respiratory support level: positive-pressure ventilation.'),
('No requirement for assisted ventilation or supplemental oxygen.','Requirement for assisted ventilation using a mask or endotracheal tube.')])
singles('immunology',[
'Systemic inflammatory immune activation.', 'Dysregulated innate immune responses during viral infection.', 'Activation of circulating monocytes in acute inflammation.', 'Altered adaptive immune responses during acute viral illness.', 'Interferon-associated antiviral immune activation.', 'Inflammatory cytokine signaling in peripheral immune cells.', 'Changes in circulating T lymphocyte activation.', 'Myeloid inflammatory response to respiratory infection.', 'Immune cell activation and stress during systemic illness.', 'Heterogeneity of the peripheral immune response to infection.'])
singles('molecular',[
'Increased expression of interferon-stimulated genes.', 'Transcriptional signatures of myeloid activation.', 'Expression programs associated with T cell activation.', 'Inflammatory transcriptional activity in circulating monocytes.', 'Cellular gene expression related to antiviral signaling.', 'Transcriptional evidence of lymphocyte proliferation.', 'Gene expression programs associated with cellular stress.', 'Altered transcriptional regulation of innate immune signaling.', 'Peripheral blood transcriptional signatures of inflammation.', 'Expression profiles associated with antigen processing and presentation.'])
singles('healthy',[
'A healthy adult without acute illness.', 'Normal resting immune physiology in peripheral blood.', 'A healthy person without symptoms of infection.', 'Physiological homeostasis in an adult.', 'An adult without an active respiratory infection.', 'Normal respiratory function in a healthy individual.', 'Healthy peripheral blood without an acute inflammatory illness.', 'An individual with stable physiological function and no acute disease.', 'A healthy person breathing normally on room air.', 'An adult without a current systemic illness.'])
singles('unrelated',[
'An uncomplicated isolated wrist fracture.', 'A localized ankle sprain without systemic complications.', 'An isolated shoulder dislocation.', 'A simple closed fracture of a finger.', 'A localized meniscal tear of the knee.', 'Uncomplicated refractive error of the eye.', 'A small noninflamed benign skin nevus.', 'An isolated mechanical low back pain episode.', 'A localized uncomplicated tendon injury.', 'An uncomplicated dental malocclusion.'])
assert len(rows)==100 and len({r['text'] for r in rows})==100
with (Path(__file__).parent/'prompts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
