import logging

from app.debug.logger import setup_logger
from app.omnidiagram.config import OmniDiagramConfig
from app.omnidiagram.evaluate import Evaluate
from app.omnidiagram.model import OmniDiagram

logger = logging.getLogger(__name__)

prompt = """Content Description:
Diagram Type: a timeline diagram
Main Theme: The diagram presents the chronological implementation timeline of security protocols related to employee onboarding within an organization throughout 2024.
Logical Flow Analysis: The timeline is segmented into three quarterly sections of the year 2024, outlining key milestones and events that progressively build the onboarding security framework. Starting in Q1 2024, the project initiates with a kickoff meeting involving HR, IT Security, and Compliance to define security requirements, followed by an IT Security risk assessment and HR’s development of standardized background check procedures. Moving into Q2 2024, the focus shifts to the deployment and approval of security measures including multi-factor authentication, mandatory security training, and the launch of an automated onboarding workflow with role-based access controls. In Q3 2024, the timeline records the completion of the first onboarding batch adhering to these protocols, an audit of the process, and finally a review and update of incident response guidelines pertinent to onboarding-related threats. This sequence highlights a structured, phased approach to implementing and refining employee onboarding security.

Style Description:
Complexity and Layout: The diagram is simple and clear in complexity, organized in a vertical timeline layout divided into quarterly sections. Each section groups related events in chronological order, facilitating an easy-to-follow progression through time.
Node and Link Styling: Events are represented as textual nodes aligned along a vertical line corresponding to their date. There are no explicit shapes like rectangles or diamonds, but each event is clearly marked by its date followed by a description. The diagram uses solid lines to connect events along the timeline, emphasizing chronological flow without any branching or decision points. The sectional divisions (Q1, Q2, Q3) are visually distinct headers that separate groups of events, contributing to readability. No special colors or borders are indicated, maintaining a clean and professional appearance.

Please generate the mermaid code based on the above description of the content and style of the diagram."""

answer = """```mermaid
timeline
  title Employee Onboarding Security Protocols Implementation Timeline
  section Q1 2024
    2024-01-10 : Kickoff meeting with HR, IT Security, and Compliance to define onboarding security requirements
    2024-02-05 : IT Security completes initial risk assessment for onboarding processes
    2024-03-01 : HR designs standardized background check procedures integrated with security policies
  section Q2 2024
    2024-04-15 : IT Security deploys multi-factor authentication for new employee account setup
    2024-05-10 : Compliance approves mandatory security training modules for all new hires
    2024-06-01 : IT and HR implement automated onboarding workflow with role-based access controls
  section Q3 2024
    2024-07-20 : First onboarding batch completes security protocols, audit conducted
    2024-08-15 : Review and update of incident response guidelines for onboarding-related threats
```"""

prompt = """放入一疊晶片後經過相機辨識好壞，透過滑軌上的天車把檢驗區的晶片夾去放，好的放一疊，壞的放一疊。
請根據上述圖表的內容描述與風格描述，生成對應的 Mermaid 程式碼。"""
if __name__ == "__main__":
    setup_logger()

    with OmniDiagram(OmniDiagramConfig()) as model:
        result = model.generate(prompt)

    logger.info(result)
    logger.info("BLEU: %.4f", Evaluate.bleu_evaluate(result, answer))
    logger.info("Mermaid renders: %s", Evaluate.mmd_evaluate(result))

