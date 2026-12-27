// @vitest-environment jsdom

import {
  cleanup,
  render,
  screen,
} from "@testing-library/react";

import userEvent from "@testing-library/user-event";

import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import "@testing-library/jest-dom/vitest";

import ResearchCopilot from "../src/ResearchCopilot";

import {
  readCredentials,
  storeCredentials,
} from "../src/conversationClient";


function reply(data: unknown, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => data,
  };
}


function publicReply(answer: string) {
  return reply({
    answer,
    model: "gemini-3.1-flash-lite",
    tool_calls: [],
  });
}


beforeEach(() => {
  window.localStorage.clear();
});


afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllGlobals();
});


describe("Public research mode", () => {

  it("requires consent and discards private drafts", async () => {

    const fetchMock = vi.fn().mockResolvedValue(
      publicReply("There are 49,686 heartbeats.")
    );

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent={false} />);

    const mode = screen.getByRole("combobox", {
      name: "Research mode",
    });

    const input = screen.getByRole("textbox", {
      name: "Research question",
    });

    expect(mode).toHaveValue("private");

    await user.type(input, "Private draft");

    await user.selectOptions(mode, "public");

    expect(input).toHaveValue("");
    expect(input).toBeDisabled();

    expect(fetchMock).not.toHaveBeenCalled();

    await user.click(screen.getByRole("checkbox"));

    expect(input).toBeEnabled();

    await user.type(input, "How many heartbeats?");

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    await screen.findByText(
      "There are 49,686 heartbeats."
    );

    expect(fetchMock.mock.calls[0][0]).toContain(
      "/api/agent/public-chat"
    );

    expect(
      JSON.parse(fetchMock.mock.calls[0][1].body)
    ).toEqual({
      question: "How many heartbeats?",
      public_data_consent: true,
    });

  });


  it("isolates public history from saved private conversations", async () => {

    const credentials = {
      conversation_id: "private-conversation",
      access_token: "private-token",
    };

    storeCredentials(credentials);

    const fetchMock = vi.fn()
      .mockResolvedValueOnce(reply({
        conversation_id: credentials.conversation_id,
        next_position: 2,
        messages: [
          {
            position: 0,
            role: "user",
            content: "Private research question",
          },
          {
            position: 1,
            role: "assistant",
            content: "Private research answer",
          },
        ],
      }))
      .mockResolvedValueOnce(
        publicReply("Public answer")
      )
      .mockResolvedValueOnce(
        publicReply("Public follow-up answer")
      );

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent />);

    await screen.findByText("Private research answer");

    const mode = screen.getByRole("combobox", {
      name: "Research mode",
    });

    await user.selectOptions(mode, "public");

    expect(
      screen.queryByText("Private research answer")
    ).not.toBeInTheDocument();

    await user.click(screen.getByRole("checkbox"));

    const input = screen.getByRole("textbox", {
      name: "Research question",
    });

    await user.type(input, "Public question");

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    await screen.findByText("Public answer");

    expect(
      JSON.parse(fetchMock.mock.calls[1][1].body)
    ).toEqual({
      question: "Public question",
      public_data_consent: true,
    });

    expect(
      fetchMock.mock.calls[1][1].headers
    ).not.toHaveProperty("X-Conversation-Token");

    await user.type(input, "Public follow-up");

    await user.click(
      screen.getByRole("button", { name: "Send" })
    );

    await screen.findByText("Public follow-up answer");

    expect(
      JSON.parse(fetchMock.mock.calls[2][1].body)
    ).toEqual({
      question: "Public follow-up",
      public_data_consent: true,
      history: [
        {
          role: "user",
          content: "Public question",
        },
        {
          role: "assistant",
          content: "Public answer",
        },
      ],
    });

    await user.click(
      screen.getByRole("button", {
        name: "Clear conversation",
      })
    );

    expect(readCredentials()).toEqual(credentials);

    await user.selectOptions(mode, "private");

    expect(
      screen.getByText("Private research answer")
    ).toBeInTheDocument();

    expect(fetchMock).toHaveBeenCalledTimes(3);

    await user.selectOptions(mode, "public");

    expect(
      screen.getByRole("checkbox")
    ).not.toBeChecked();

  });


  it("reports public API failures without silently using Ollama", async () => {

    const fetchMock = vi.fn().mockResolvedValue(
      reply({
        detail: "Public research mode is disabled.",
      }, 503)
    );

    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();

    render(<ResearchCopilot persistent={false} />);

    await user.selectOptions(
      screen.getByRole("combobox"),
      "public"
    );

    await user.click(screen.getByRole("checkbox"));

    await user.click(
      screen.getByRole("button", {
        name: "How many heartbeats are in our held-out dataset?",
      })
    );

    await screen.findByText(
      "Public research mode is disabled."
    );

    expect(fetchMock).toHaveBeenCalledTimes(1);

  });

});
